"""Audit the actual normalized B601 labels, effective flow-loss weights, padding and step logs."""

import ast
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from analyze_motion import CORPUS, HERE, PAIR, PROJECT, stage5

TRAIN_TREE = Path.home() / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla"
sys.path.insert(0, str(TRAIN_TREE / "src"))
from lerobot.policies.pi0.modeling_pi0 import PI0Policy  # noqa: E402


def dataset_coords(entries, starts, selected, norm):
    """Return normalized valid labels and within-source changes; each tested slot has equal weight."""
    windows = []
    for uid in selected:
        table = next((CORPUS / entries[uid]["root"] / "data").rglob("*.parquet"))
        t = pq.read_table(table, columns=["action", "observation.state"])
        action = np.asarray(t["action"].to_pylist(), dtype=np.float32)
        state = np.asarray(t["observation.state"].to_pylist(), dtype=np.float32)
        src = np.asarray(starts[uid], dtype=int)
        x = action[src[:, None] + np.arange(50)].copy()
        x[:, :, :6] -= state[src, None, :6]
        windows.append(x)
    physical = np.concatenate(windows)
    return physical, (physical - np.asarray(norm["mean"], np.float32)) / (
        np.asarray(norm["std"], np.float32) + np.float32(1e-8)
    )


def stats_per_axis(physical, z, axes, partition):
    """Report physical and normalized ranges and signal variation within an individual plan."""
    rows = []
    for j, axis in enumerate(axes):
        vec = z[:, :, j].astype(np.float64)
        shape = vec - vec[:, :1]
        q = np.quantile(vec, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1])
        rows.append(
            {
                "partition": partition,
                "axis": axis,
                "windows": len(z),
                "valid_slots": vec.size,
                "physical_mean_deg": float(np.mean(physical[:, :, j], dtype=np.float64)),
                "physical_std_deg": float(np.std(physical[:, :, j], dtype=np.float64)),
                "z_mean": float(vec.mean()),
                "z_std": float(vec.std()),
                **{
                    name: float(x)
                    for name, x in zip(
                        ("z_min", "z_p01", "z_p05", "z_p50", "z_p95", "z_p99", "z_max"), q, strict=True
                    )
                },
                "fraction_abs_z_above_2": float(np.mean(np.abs(vec) > 2)),
                "fraction_abs_z_above_3": float(np.mean(np.abs(vec) > 3)),
                "rms_z": float(np.sqrt(np.square(vec).mean())),
                "rms_source0_z": float(np.sqrt(np.square(vec[:, 0]).mean())),
                "rms_within_excursion_z": float(np.sqrt(np.square(shape).mean())),
                "within_mean_abs_z": float(np.abs(shape).mean()),
                "within_abs_p95_z": float(np.quantile(np.abs(shape), 0.95)),
            }
        )
    return rows


def trace_loss(arm, axes):
    """Read only completed trace segments, reconstruct each native loss from real effective axes."""
    directory = PAIR / "training" / arm / "paired_receipts"
    dim = int(arm[1])
    rows = []
    hashes = {}
    for step in (50, 300, 500):
        gate = json.loads((directory / f"gate_{step}.json").read_text(encoding="utf-8"))
        assert gate["passed"] and gate["real_updates"] == step
        path = directory / gate["trace"]
        hashes[gate["trace"]] = stage5.digest(path)
        with path.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    assert [r["step"] for r in rows] == list(range(1, 501))
    losses = np.array([r["per_axis_flow_loss"] for r in rows], dtype=np.float64)
    assert losses.shape == (500, dim)
    measured = np.array([r["loss"] for r in rows])
    err = float(np.abs(measured - losses.mean(1)).max())
    assert err < 2e-6
    out = []
    for name, interval in (
        ("all_500", slice(None)),
        ("first_50", slice(0, 50)),
        ("last_50", slice(450, 500)),
    ):
        per_axis = losses[interval].mean(0)
        for j, val in enumerate(per_axis):
            out.append(
                {
                    "arm": arm,
                    "interval": name,
                    "axis": axes[j],
                    "updates": len(losses[interval]),
                    "axis_flow_mse": float(val),
                    "contribution_to_total_scalar_loss": float(val / dim),
                    "fraction_of_observed_mean_flow_loss": float(val / per_axis.sum()),
                    "scalar_mean_flow_loss": float(per_axis.mean()),
                }
            )
    draws = defaultdict(list)
    for row in rows:
        for uid, frame in row["windows"]:
            draws[uid].append(frame)
    return (
        out,
        draws,
        {
            "max_absolute_logged_minus_reconstructed_loss": err,
            "verified_updates": 500,
            "trace_sha256": hashes,
        },
    )


def verify_source_methods():
    """Compare methods defining targets, channel mixing and loss reduction against the pinned commit."""
    name = "src/lerobot/policies/pi0/modeling_pi0.py"
    old = subprocess.check_output(["git", "show", "3f1330c8:" + name], cwd=PROJECT)
    on_disk = (TRAIN_TREE / name).read_bytes()

    def methods(code):
        classes = {n.name: n for n in ast.parse(code).body if isinstance(n, ast.ClassDef)}
        return {
            f"{cl}.{f.name}": ast.dump(f, include_attributes=False)
            for cl, need in (
                ("PI0Policy", {"prepare_action", "forward"}),
                ("PI0Pytorch", {"embed_suffix", "forward", "sample_actions"}),
            )
            for f in classes[cl].body
            if isinstance(f, ast.FunctionDef) and f.name in need
        }

    a, b = methods(old), methods(on_disk)
    assert a == b and len(a) == 5
    return {key: hashlib.sha256(value.encode()).hexdigest() for key, value in sorted(a.items())}


def probe_native_forward(z_batch, noise, dim):
    """Run the real PI0Policy.forward reducer on CPU with a controlled velocity tensor instead of a network."""
    clean = torch.as_tensor(z_batch[:1, :, :dim]).float()
    rand = torch.from_numpy(noise.copy())
    proxy = SimpleNamespace(
        config=SimpleNamespace(
            max_state_dim=32, max_action_dim=32, output_features={"action": SimpleNamespace(shape=(dim,))}
        )
    )
    proxy._preprocess_images = lambda batch: ([], [])
    proxy.prepare_state = lambda batch: PI0Policy.prepare_state(proxy, batch)
    proxy.prepare_action = lambda batch: PI0Policy.prepare_action(proxy, batch)
    batch = {
        "observation.state": torch.zeros(1, 7),
        "action": clean,
        "observation.language.tokens": torch.ones(1, 1, dtype=torch.int64),
        "observation.language.attention_mask": torch.ones(1, 1, dtype=torch.bool),
        "action_is_pad": torch.zeros(1, 50, dtype=torch.bool),
    }
    padded = proxy.prepare_action(batch)
    assert padded.shape == rand.shape == (1, 50, 32) and torch.all(padded[:, :, dim:] == 0)
    target_flow = rand - padded
    raw_pred = torch.zeros_like(target_flow, requires_grad=True)
    proxy.model = SimpleNamespace(
        sample_noise=lambda shape, device: rand, sample_time=lambda batch_size, device: torch.tensor([0.5])
    )

    def base_flow(images, mask, tokens, tokenmask, state, actions, noise_sample, time):
        assert torch.equal(actions, padded) and torch.equal(noise_sample, rand)
        return torch.nn.functional.mse_loss(raw_pred, noise_sample - actions, reduction="none")

    proxy.model.forward = base_flow
    scalar, parts = PI0Policy.forward(proxy, batch)
    grad = torch.autograd.grad(scalar, raw_pred)[0]
    assert torch.count_nonzero(grad[:, :, dim:]) == 0
    assert torch.count_nonzero(grad[:, :, :dim]) == raw_pred[:, :, :dim].numel()
    explicit = (target_flow[:, :, :dim] ** 2).mean()
    torch.testing.assert_close(scalar, explicit)
    values = scalar.detach().item()
    with torch.no_grad():
        raw_pred[:, :, dim:] = 10000.0
        dirty, _ = PI0Policy.forward(proxy, batch)
        torch.testing.assert_close(dirty, scalar, rtol=0, atol=0)
        # Setting the time-padding field alone leaves native scalar unchanged. Real study windows are fully valid.
        batch["action_is_pad"][:, -1] = True
        marked, _ = PI0Policy.forward(proxy, batch)
        torch.testing.assert_close(marked, scalar, rtol=0, atol=0)
    return {
        "dim": dim,
        "all_spatial_dims": 32,
        "effective_loss_scalars_per_source": 50 * dim,
        "invalid_time_slots_in_real_windows": 0,
        "flow_mse": values,
        "reported_dims": len(parts["loss_per_dim"]),
        "valid_nonzero_output_gradients": int(torch.count_nonzero(grad[:, :, :dim])),
        "padding_nonzero_output_gradients": int(torch.count_nonzero(grad[:, :, dim:])),
        "padding_noise_nonzero": int(torch.count_nonzero(rand[:, :, dim:])),
        "padding_clean_targets_nonzero": int(torch.count_nonzero(padded[:, :, dim:])),
        "padding_10000_velocity_changes_scalar_by": float(dirty - scalar.detach()),
        "mark_one_actual_valid_time_slot_as_padding_changes_scalar_by": float(marked - scalar.detach()),
    }


def main():
    """Build split-specific training-coordinate and native FM diagnostic receipts without GPU or fitting."""
    stats_root = PROJECT / "outputs/b601_stage5_native/data"
    norm = json.loads((stats_root / "action_stats.json").read_text(encoding="utf-8"))["action"]
    manifest = json.loads((stats_root / "window_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    axes = [*protocol["arms"], "gripper.pos"]
    uids = list(manifest["starts_by_run"])
    tr = [u for u in uids if u not in protocol["held_out_run_uids"]]
    held = protocol["held_out_run_uids"]
    observed, losses = {}, []
    traces = {}
    for arm in ("A6", "A7"):
        info, draws, rec = trace_loss(arm, axes)
        observed[arm] = draws
        losses.extend(info)
        traces[arm] = rec
    assert observed["A6"] == observed["A7"] and set(observed["A6"]) == set(tr)
    stage5.write_csv(HERE / "observed_flow_by_axis.csv", losses)
    samples, probes = {}, []
    distributions = []
    noise = np.load(PAIR / protocol["noise_artifact"], allow_pickle=False)
    groups = (
        ("train_all_eligible", manifest["starts_by_run"], tr),
        ("actual_1000_train_windows", observed["A6"], tr),
        ("train64_diagnostic", protocol["starts_by_run"], tr),
        ("dev52_diagnostic", protocol["starts_by_run"], held),
        ("dev_all_eligible", manifest["starts_by_run"], held),
    )
    for title, starts, partition in groups:
        physical, z = dataset_coords(protocol["runs"], starts, partition, norm)
        distributions.extend(stats_per_axis(physical, z, axes, title))
        samples[title] = len(z)
        if title == "train_all_eligible":
            np.testing.assert_allclose(z.mean(axis=(0, 1), dtype=np.float64), 0, atol=1e-6)
            np.testing.assert_allclose(z.std(axis=(0, 1), dtype=np.float64), 1, atol=1e-6)
        if title == "actual_1000_train_windows":
            for dim in (6, 7):
                probes.append(probe_native_forward(z, noise, dim))
    stage5.write_csv(HERE / "normalized_axes.csv", distributions)
    rows = []
    for dim in (6, 7):
        sigma = np.array(norm["std"][:dim])
        coeff = 1 / (dim * sigma**2)
        for j, axis in enumerate(axes[:dim]):
            rows.append(
                {
                    "arm": f"A{dim}",
                    "axis": axis,
                    "mean_in_physical_coordinates_deg": norm["mean"][j],
                    "scale_deg": sigma[j],
                    "normalized_channel_fraction": 1 / dim,
                    "per_slot_per_channel_direct_weight": 1 / (dim * 50),
                    "coefficient_for_squared_physical_flow_residual_per_slot": coeff[j],
                    "relative_share_if_every_axis_has_same_physical_velocity_residual": coeff[j]
                    / coeff.sum(),
                }
            )
    stage5.write_csv(HERE / "effective_weights.csv", rows)
    receipt = {
        "native_commit": "3f1330c8",
        "exact_source_method_AST_digests": verify_source_methods(),
        "sampling_windows": samples,
        "loss_reconstruction": traces,
        "cpu_exact_reducer_test": probes,
        "probe_scope": "Production PI0Policy.forward reduction and prepare_action with real normalized labels and measured reference random tensor; stub velocity prediction instead of transformer; no optimization or GPU use.",
        "loss": "t*noise+(1-t)*normalized_action is the noisy 32-D input, u_t=noise-normalized_action is the flow-matching target. Direct MSE truncated to first 6 or 7 axes before averaging across slots. Padded noisy inputs can couple through dense action_in_proj and attention; direct-zero output gradient is not evidence of no indirect influence.",
        "normalization_source_sha256": stage5.digest(stats_root / "action_stats.json"),
        "all_valid_windows_sha256": stage5.digest(stats_root / "windows.csv"),
    }
    (HERE / "flow_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(samples, [(r["dim"], r["padding_nonzero_output_gradients"]) for r in probes])


if __name__ == "__main__":
    main()
