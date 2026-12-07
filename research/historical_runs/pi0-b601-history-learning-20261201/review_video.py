"""Extract synchronized, labeled contact sheets from the recorded camera files using native frame numbers."""

import argparse
import json
import os
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = Path.home() / "work/force-vla"
CORPUS = Path(os.environ.get("B601_CORPUS", PROJECT / "data/b601_demos"))
DEFAULT_INDEX = PROJECT / "code/examples/force_teacher/teacher_pilot_index.json"
if not DEFAULT_INDEX.exists() and os.name == "nt":
    DEFAULT_INDEX = (
        Path.home()
        / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla/examples/force_teacher/teacher_pilot_index.json"
    )
INDEX = Path(os.environ.get("B601_INDEX", DEFAULT_INDEX))
REVIEW = HERE / "video_review"
entries = {
    e["run_uid"][:8]: e
    for e in json.loads(INDEX.read_text(encoding="utf-8-sig"))["episodes"]
}
try:
    font = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 15)
except OSError:
    font = ImageFont.load_default()


def grab(e, camera, frames):
    path = CORPUS / e["root"] / e["videos"][camera][0]
    desired = set(frames)
    result = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert float(stream.average_rate) == 50, (path, stream.average_rate)
        assert stream.frames == e["frames"], (path, stream.frames, e["frames"])
        begin = int(stream.start_time or 0)
        for n, fr in enumerate(container.decode(stream)):
            if n in desired:
                # Frame t maps to t/50 in each single-episode local video.
                assert abs(float((fr.pts - begin) * fr.time_base) - n / 50) < 0.001
                result[n] = fr.to_image().convert("RGB")
            if n >= max(desired):
                break
    assert set(result) == desired
    return result


def sheet(key, frames, suffix, width=230, cols=6, front_box=None, wrist_box=None):
    e = entries[key]
    frames = sorted({max(0, min(e["frames"] - 1, int(t))) for t in frames})
    views = [grab(e, name, frames) for name in ("front", "wrist")]
    h = int(width * 0.75)
    cellh = 2 * h + 23
    out = Image.new(
        "RGB",
        (min(cols, len(frames)) * width, ((len(frames) + cols - 1) // cols) * cellh),
        "white",
    )
    pen = ImageDraw.Draw(out)
    for j, t in enumerate(frames):
        x = (j % cols) * width
        y = (j // cols) * cellh
        pen.text((x + 4, y + 2), f"{key}   f {t}", fill="#192636", font=font)
        for k, box in enumerate((front_box, wrist_box)):
            img = views[k][t]
            if box:
                img = img.crop(box)
            img.thumbnail((width, h))
            out.paste(
                img,
                (x + (width - img.width) // 2, y + 22 + k * h + (h - img.height) // 2),
            )
    out.save(REVIEW / f"{key}_{suffix}.jpg", quality=91, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--suffix", default="overview")
    ap.add_argument("--frames", type=int, nargs="+")
    ap.add_argument("--front-box", type=int, nargs=4)
    ap.add_argument("--wrist-box", type=int, nargs=4)
    ap.add_argument("--width", type=int, default=220)
    ap.add_argument("--cols", type=int, default=6)
    args = ap.parse_args()
    for key in args.keys or entries:
        e = entries[key]
        release = e["exit_force_track_frame_indices"][0]
        start = next(
            s["start"]
            for s in e["gripper_stage_ranges"]
            if s["gripper_source"] == "transition"
        )
        frames = args.frames or [
            start,
            start + 20,
            start + 42,
            start + 64,
            start + 88,
            (start + release) // 2,
            release - 84,
            release - 64,
            release - 44,
            release - 28,
            release - 12,
            release + 12,
        ]
        sheet(
            key,
            frames,
            args.suffix,
            args.width,
            args.cols,
            args.front_box,
            args.wrist_box,
        )
