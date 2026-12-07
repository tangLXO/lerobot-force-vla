"""Supervision is confined to training rows. Source-time inference takes observations only."""

from itertools import product

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from stage7_semantic_experiment.assets import ANN, STAGE4, TOP, programs, read_csv, save_json, sha
from torch.nn import functional

from lerobot.force_student.pilot_data import causal_inputs, load_pilot_data
from lerobot.policies.pi0.grounded_task import OBJECTS, ROLES, number_candidates
from lerobot.policies.pi0.stage7_semantics import LanguageConditionHead, ObservationIntentHead

SEED = 417
LANG_STEPS, MODE_STEPS = 240, 180


def target_for(program):
    """Training or scoring labels from the authored program, never inference inputs."""
    values = number_candidates(program["text"])[1]
    targets = [float("nan"), float("nan")]
    for owner, value in zip(program["binding"], values, strict=True):
        if owner in (0, 1):
            targets[owner] = value
    return targets


def labels(annotation, count):
    f = np.arange(count)
    on = int(annotation["teacher_hold_on"])
    grasp = np.where(f >= on, 0, np.where(f >= on - 50, 1, -1))
    release = np.full(count, -1)
    release[(f >= on) & (f < int(annotation["air_stop_exclusive"]))] = 0
    if annotation["stable_start"]:
        release[(f >= int(annotation["stable_start"])) & (f < int(annotation["stable_stop_exclusive"]))] = 1
    return np.stack((grasp, release), axis=1)


def control_intent_labels(annotation, count):
    """Ambiguous set-down and reset are left ungraded. Pre-authorization has its own label."""
    frame = np.arange(count)
    on, off = int(annotation["teacher_hold_on"]), int(annotation["teacher_effective_open"])
    feedback = (frame > on) & (frame < int(annotation["air_stop_exclusive"]))
    follow = (frame < on) | (frame >= off)
    return np.where(feedback, 1, np.where(follow, 0, -1))[:, None]


def source_features(ep, visual):
    """Use the continuous acquisition clock. No logged Owner or Teacher mode enters this call."""
    t = ep.ticks
    hist = causal_inputs(ep, 100, boundary="observation")
    mask, force = hist["force_mask"], hist["force"]
    counts = mask.sum(1)
    first = mask.argmax(1)
    oldest = force[np.arange(len(t)), first]
    current = t[["force_left_N", "force_right_N"]].to_numpy(dtype=np.float32)
    # The last column explicitly records missing history; division never invents extra samples.
    mean = (force * mask[..., None]).sum(1) / np.maximum(counts, 1)[:, None]
    trend = np.where(counts[:, None] > 1, current - oldest, 0.0)
    q = t[[*(f"arm_{i}_deg" for i in range(6)), "q_measured_deg"]].to_numpy(dtype=np.float32)
    age = t.decision_anchor_ns.to_numpy()[:, None] - t[[f"arm_{i}_rx_ns" for i in range(6)]].to_numpy()
    valid = (t.current_position_valid & t.current_force_valid).to_numpy()
    valid &= (
        (counts > 0)
        & np.isfinite(q).all(1)
        & np.all((age >= 0) & (age <= t.joint_feedback_max_age_ms.to_numpy()[:, None] * 1e6), axis=1)
    )
    physical = np.column_stack([q, current, mean, trend, counts > 1]).astype(np.float32)
    return torch.cat([visual, torch.from_numpy(np.nan_to_num(physical))], dim=1), valid


def checked_sources(out):
    episodes = load_pilot_data(TOP)
    annotations = {a["run_uid"]: a for a in read_csv(ANN)}
    old = pd.read_csv(STAGE4 / "real_sources.csv")
    image = torch.load(out / "visual.pt", map_location="cpu", weights_only=True)
    sources = []
    for ep in episodes:
        uid, ticks = ep.run_uid, ep.ticks
        a = annotations[uid]
        if (ep.split == "train") != (a["split"] == "train"):
            raise ValueError("Annotation split and shared pilot split differ")
        historic = old.loc[old.run_uid == uid]
        frames = historic.frame_index.to_numpy()
        if not np.array_equal(ticks.decision_anchor_ns.to_numpy()[frames], historic.source_observation_ns):
            raise ValueError("Visual/tactile source clocks differ from the frozen annotations")
        features, valid = source_features(ep, image["visual"][uid])
        sources.append((ep, a, features, valid, image["object_prob"][uid]))
    return sources


def train_language(bank, train, curve):
    model = LanguageConditionHead()
    pos = {s: i for i, s in enumerate(bank["sentences"])}
    ids = torch.tensor([pos[p["text"]] for p in train])
    force = torch.tensor([target_for(p) for p in train])
    roles = torch.tensor([[ROLES.index(r) for r in p["roles"]] for p in train])
    real = torch.tensor([i for i, p in enumerate(train) if p["group"] == "real_train"])
    synthetic = torch.tensor([i for i, p in enumerate(train) if p["group"] != "real_train"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    gen = torch.Generator().manual_seed(SEED + 1)
    for step in range(1, LANG_STEPS + 1):
        ix = torch.cat(
            [
                real[torch.randint(len(real), (12,), generator=gen)],
                synthetic[torch.randint(len(synthetic), (20,), generator=gen)],
            ]
        )
        predicted, _, logits = model(bank["tokens"][ids[ix]].float(), bank["mask"][ids[ix]])
        targets = force[ix]
        known = torch.isfinite(targets)
        numeric_loss = functional.mse_loss(predicted[known], targets[known])
        role_loss = functional.cross_entropy(logits.flatten(0, 1), roles[ix].flatten())
        loss = numeric_loss + role_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(
            {
                "model": "language",
                "step": step,
                "loss": float(loss.detach()),
                "force_mse": float(numeric_loss.detach()),
                "role_ce": float(role_loss.detach()),
            }
        )
    return model.eval()


def train_mode(sources, curve, *, control_intent=False):
    xs, ys, owners = [], [], []
    for i, (ep, a, x, valid, _) in enumerate(sources):
        if ep.split != "train":
            continue
        y = (control_intent_labels if control_intent else labels)(a, len(x))
        take = valid & np.any(y >= 0, axis=1)
        xs.append(x[take])
        ys.append(torch.from_numpy(y[take]))
        owners.append(torch.full((int(take.sum()),), i))
    x, y, owner = torch.cat(xs), torch.cat(ys), torch.cat(owners)
    model = ObservationIntentHead(x.shape[1], outputs=y.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.1))
    weights = torch.zeros_like(y, dtype=torch.float32)
    for task, label in product(range(y.shape[1]), range(2)):
        match = y[:, task] == label
        runs = owner[match].unique()
        if not len(runs):
            raise ValueError("No independent training episode supports this permission class")
        for run in runs:
            chosen = match & (owner == run)
            weights[chosen, task] = 1 / (2 * y.shape[1] * len(runs) * chosen.sum())
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for step in range(1, MODE_STEPS + 1):
        logit = model(x)
        loss = (
            functional.binary_cross_entropy_with_logits(logit, y.clamp_min(0).float(), reduction="none")
            * weights
        ).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(
            {
                "model": "control_mode" if control_intent else "permissions",
                "step": step,
                "loss": float(loss.detach()),
            }
        )
    return model.eval()


def fit(out):
    torch.manual_seed(SEED)
    sources = checked_sources(out)
    bank = torch.load(out / "unmasked_tokens.pt", weights_only=True)
    train, _ = programs()
    recordings = {ep.task for ep, *_ in sources if ep.split == "train"}
    if {p["text"] for p in train if p["group"] == "real_train"} != recordings:
        raise ValueError("Recorded training text differs from the eight declared runs")
    curve = []
    language = train_language(bank, train, curve)
    mode = train_mode(sources, curve)
    follow = train_mode(sources, curve, control_intent=True)
    save_file(language.state_dict(), out / "language_condition.safetensors")
    save_file(mode.state_dict(), out / "observed_intent.safetensors")
    save_file(follow.state_dict(), out / "control_intent.safetensors")
    pd.DataFrame(curve).to_csv(out / "curves.csv", index=False)
    save_json(
        out / "fit.json",
        {
            "seed": SEED,
            "language_steps": LANG_STEPS,
            "mode_steps": MODE_STEPS,
            "language_optim": "AdamW lr .002, wd .01; batch 12 real strings + 20 generated",
            "mode_optim": "AdamW lr .003, wd .01; full batch, equal objective/class/run weight",
            "train_runs": [ep.run_uid for ep, *_ in sources if ep.split == "train"],
            "dev_runs": [ep.run_uid for ep, *_ in sources if ep.split == "dev"],
            "readout_parameters": {
                "language": sum(p.numel() for p in language.parameters()),
                "mode": sum(p.numel() for p in mode.parameters()),
                "control_intent": sum(p.numel() for p in follow.parameters()),
            },
            "physical_feature_order": "stage4 frozen 48-D two-camera grid encoding; 7 measured joint positions; 2 current forces; 2 native 100 ms source/arrival-masked means; 2 changes from oldest valid force; trend availability",
            "numeric_training": "Authored scalar in N is a supervised output of z; the input is unmasked PI0 text tokens",
            "annotation_sha256": sha(ANN),
            "program_sha256": sha(STAGE4 / "expanded_curriculum.json"),
            "language_weights_sha256": sha(out / "language_condition.safetensors"),
            "intent_weights_sha256": sha(out / "observed_intent.safetensors"),
            "control_intent_weights_sha256": sha(out / "control_intent.safetensors"),
            "data_contract_version": "1.0.0",
            "latent_width": 8,
            "permission_threshold": 0.5,
            "source_history_ms": 100,
            "source_history_boundary": "observation",
            "torch": torch.__version__,
        },
    )
    export_conditions(out, sources, bank, language, mode, follow)


@torch.inference_mode()
def export_conditions(out, sources, bank, language, mode, follow):
    observed = []
    ids = {s: i for i, s in enumerate(bank["sentences"])}
    transfer = ROLES.index("transfer")
    hold = ROLES.index("hold")
    for ep, _, features, valid, obj_prob in sources:
        i = ids[ep.task]
        raw, z, role = language(bank["tokens"][i : i + 1].float(), bank["mask"][i : i + 1])
        obj = obj_prob.argmax(-1)
        role = role[0, obj].softmax(-1)
        local = mode(features).sigmoid()
        probabilities = torch.stack(
            [local[:, 0] * (role[:, transfer] + role[:, hold]), local[:, 1] * role[:, transfer]], 1
        ).numpy()
        p = (
            ep.ticks[["run_uid", "episode_uid", "frame_index", "decision_anchor_ns"]]
            .copy()
            .rename(columns={"decision_anchor_ns": "source_ns"})
        )
        p["split"] = ep.split
        p["c1_force_N"] = raw[0, obj].numpy()
        for j in range(z.shape[-1]):
            p[f"z{j}"] = z[0, obj, j].numpy()
        p["mode_valid"] = valid
        p["condition_valid"] = np.isfinite(p.c1_force_N) & (p.c1_force_N >= 0)
        p["p_grasp"], p["p_release"] = np.where(valid[:, None], probabilities, np.nan).T
        p["p_grasp_observation_only"], p["p_release_observation_only"] = np.where(
            valid[:, None], local.numpy(), np.nan
        ).T
        p_feedback = follow(features).sigmoid().flatten().numpy()
        p["p_feedback_intent"] = np.where(valid, p_feedback, np.nan)
        p["requested_mode"] = np.where(
            valid, np.where(p_feedback >= 0.5, "force_feedback", "position_follow"), None
        )
        p["predicted_object"] = [OBJECTS[k] for k in obj.tolist()]
        p["language_role"] = [ROLES[k] for k in role.argmax(1).tolist()]
        p["producer"] = "pi0_text_b601_s7_shared_z8_s417+observed_intent_s417"
        observed.append(p)
    conditions = pd.concat(observed, ignore_index=True)
    if conditions.duplicated(["run_uid", "frame_index"]).any() or len(conditions) != 14117:
        raise ValueError("Incomplete frame-aligned task condition export")
    conditions.to_parquet(out / "conditions.parquet", index=False)
    return conditions


def score(out):
    from stage7_semantic_experiment.scoring import run_scores

    sources = checked_sources(out)
    bank = torch.load(out / "unmasked_tokens.pt", weights_only=True)
    language = LanguageConditionHead().eval()
    language.load_state_dict(load_file(out / "language_condition.safetensors"))
    mode = ObservationIntentHead(sources[0][2].shape[1]).eval()
    mode.load_state_dict(load_file(out / "observed_intent.safetensors"))
    follow = ObservationIntentHead(sources[0][2].shape[1], outputs=1).eval()
    follow.load_state_dict(load_file(out / "control_intent.safetensors"))
    saved = pd.read_parquet(out / "conditions.parquet")
    # Compare reloaded inference to the training-time export without writing over it.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        reloaded = export_conditions(Path(tmp), sources, bank, language, mode, follow)
        pd.testing.assert_frame_equal(reloaded, saved, check_exact=True)
    with torch.inference_mode():
        run_scores(out, sources, bank, language, mode, saved)
