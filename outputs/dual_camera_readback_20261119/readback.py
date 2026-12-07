"""Run from the repository root with uv run --no-sync python <this file>."""
import json
from pathlib import Path

import draccus
import numpy as np
import torch
from PIL import Image, ImageDraw

from lerobot.scripts.lerobot_train import (
    ParallelDims, TrainPipelineConfig, make_dataloaders, make_train_eval_datasets,
)

OUT = Path(__file__).resolve().parent
ROOT = Path("outputs/teacher_bottle_grasp_3n_home_20261103")
RESUME = Path("outputs/teacher_capture_hardware_20261028_03/dataset")
CONFIG = Path("outputs/pi0_language_target_20261113/train_only_configs/train_B.json")
CAMS = ("front", "wrist")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def loader(root, episodes):
    with draccus.config_type("json"):
        cfg = draccus.parse(TrainPipelineConfig, CONFIG, args=[])
    cfg.dataset.root = root.resolve()
    cfg.dataset.episodes = episodes
    cfg.num_workers = 0
    cfg.batch_size = 8
    ds, ev = make_train_eval_datasets(cfg)
    dl, _ = make_dataloaders(cfg, ds, ev, 0, ParallelDims.from_config(cfg.parallelism, 1, "cpu"))
    return dl


def picture(batch, pos, label):
    row = Image.new("RGB", (640, 265))
    for i, cam in enumerate(CAMS):
        x = batch["observation.images." + cam][pos]
        assert x.shape == (3, 480, 640)
        if x.is_floating_point():
            x = (x * 255).round()
        pic = Image.fromarray(x.byte().permute(1, 2, 0).numpy()).resize((320, 240))
        row.paste(pic, (320*i, 25))
        ImageDraw.Draw(row).text((320*i+4, 5), f"{label}  {cam}", fill="white")
    return row


def sheet(rows, filename):
    img = Image.new("RGB", (640, 265*len(rows)))
    for i, row in enumerate(rows):
        img.paste(row, (0, i*265))
    img.save(OUT / filename)


def episode():
    meta = next(m for p in (ROOT/"meta/teacher_episodes").glob("*.json") if (m:=read(p))["episode_index"]==0)
    frames, controls = {}, {}
    for f in (ROOT/meta["files"]["frames"]["path"]).read_text(encoding="utf8").splitlines():
        r = json.loads(f)
        frames[r["frame_index"]] = r
    with (ROOT/meta["files"]["control"]["path"]).open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            controls[r["tick_id"]] = r
    targets = [0, 126, 127, 128, 250, 420, 552, 562, 580, 606, 2523]
    shots, seen = {}, set()
    expected = []
    for i in range(meta["frame_count"]):
        f = frames[i]
        c = controls[f["control_tick_id"]]
        assert f["decision_anchor_ns"] == c["decision_anchor_ns"] and f["action_valid"]
        assert c["send_status"] == "submitted" and all(j["status"]=="success" for j in c["per_joint_results"])
        assert all(z["timestamp_ns"] <= z["arrival_timestamp_ns"] <= f["decision_anchor_ns"] for z in f["cameras"].values())
        a = [c["submitted_action"][k+".pos"] for k in meta["joint_names"]]
        assert a == f["action_deg"]
        expected.append(a)
    expected = np.asarray(expected, dtype=np.float32)
    events = []
    for b in loader(ROOT, [0]):
        ix = b["frame_index"].numpy()
        horizon = np.arange(b["action"].shape[1])
        inds = ix[:,None] + horizon
        ok = inds < len(expected)
        assert np.array_equal(b["action_is_pad"].numpy(), ~ok)
        assert np.array_equal(b["action"].numpy()[ok], expected[inds[ok]])
        for pos, idx in enumerate(ix.tolist()):
            assert idx not in seen and b["episode_index"][pos].item()==0
            seen.add(idx)
            f = frames[idx]
            assert np.array_equal(b["observation.tactile"][pos].numpy(), np.float32(f["tactile_N"]))
            if idx in targets:
                shots[idx] = picture(b, pos, f"ep0 f{idx} tick{f['control_tick_id']}")
                c = controls[f["control_tick_id"]]
                events.append(dict(frame=idx,tick=c["tick_id"],time_s=float(b["timestamp"][pos]),force_N=c["force_mean_N"],action=expected[idx].tolist(),
                    age_ms=[(f["decision_anchor_ns"]-f["cameras"][cam]["timestamp_ns"])/1e6 for cam in CAMS],
                    transition=c["hybrid_transition"],delta_contact=c["delta_contact_deg"],I=c["delta_i_deg"],P=c["delta_p_deg"]))
    assert len(seen)==meta["frame_count"]
    sheet([shots[i] for i in targets], "grasp.jpg")
    (OUT/"events.json").write_text(json.dumps(sorted(events,key=lambda row:row["frame"]),indent=2),encoding="utf8")
    print("verified",len(seen),flush=True)


def restart():
    dl = loader(RESUME,[2,3])
    ds = dl.dataset
    ends = {2:2070,3:0}
    indices = [ds.absolute_to_relative_idx[int(ds.meta.episodes[ep]["dataset_from_index"])+i] for ep,i in ends.items()]
    dl.batch_sampler.sampler = indices
    b = next(iter(dl))
    assert list(zip(b["episode_index"].tolist(),b["frame_index"].tolist())) == list(ends.items())
    sheet([picture(b,j,f"ep{ep} f{i}") for j,(ep,i) in enumerate(ends.items())],"restart.jpg")


if __name__ == "__main__":
    import sys
    torch.set_num_threads(2)
    if "restart" in sys.argv:
        restart()
    else:
        episode()
