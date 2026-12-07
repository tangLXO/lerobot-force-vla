"""Review both cameras without reading predictions; optionally export the scored worst clips."""

import argparse
import csv
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
CORPUS = RUNS.parent / "data/b601_demos"
ANNOTATIONS = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
CAMERAS = ("front", "wrist")
REVIEW_FRAMES = {
    "7816e7b8": [0, 95, 125, 220, 310, 387, 435, 450, 465, 472, 480, 488, 500, 520, 535, 550, 562, 570, 578, 588, 598, 608, 628, 656],
    "9d6d8602": [0, 110, 160, 215, 300, 451, 480, 500, 516, 528, 536, 544, 552, 564, 576, 588, 596, 608, 620, 632, 646, 656, 665, 682],
}


def select_frames(a, numbers):
    desired = set(numbers)
    frames = {t: [] for t in numbers}
    for camera in CAMERAS:
        files = list((CORPUS / a["root"] / "videos" / f"observation.images.{camera}").rglob("*.mp4"))
        assert len(files) == 1
        with av.open(str(files[0])) as video:
            stream = video.streams.video[0]
            assert stream.frames == int(a["frames"]) and stream.average_rate == 50
            for t, frame in enumerate(video.decode(stream)):
                if t in desired:
                    assert abs(float((frame.pts - (stream.start_time or 0)) * frame.time_base) - t / 50) < 0.001
                    frames[t].append(frame.to_image())
                if t == max(desired):
                    break
    assert all(len(images) == 2 for images in frames.values())
    return frames


def panel(views, frame, width, label):
    h = width * 9 // 16
    margin = 22
    rendered = Image.new("RGB", (width * 2, h + margin), "white")
    for idx, image in enumerate(views):
        rendered.paste(ImageOps.contain(image, (width, h)), (idx * width, margin))
    draw = ImageDraw.Draw(rendered)
    draw.text((3, 2), f"{frame}  front    {label}", fill="black")
    draw.text((width + 3, 2), "wrist", fill="black")
    return rendered


def review(a):
    frames = select_frames(a, REVIEW_FRAMES[a["run"]])
    for part in (0, 1):
        samples = list(frames)[part * 12 : (part + 1) * 12]
        w = 220
        tile_h = w * 9 // 16 + 22
        sheet = Image.new("RGB", (4 * w, 6 * tile_h), "white")
        for idx, t in enumerate(samples):
            sheet.paste(panel(frames[t], t, w, ""), (idx % 2 * 2 * w, idx // 2 * tile_h))
        sheet.save(HERE / f"phase_review_{a['run']}_{part + 1}.jpg", quality=94)


def clip(a, row, scores):
    lo, hi = int(row["clip_start"]), int(row["clip_stop"])
    axis = row["axis"]
    frames = select_frames(a, list(range(lo, hi)))
    with av.open(str(HERE / row["clip"]), "w") as out:
        encoded = out.add_stream("libx264", rate=50)
        encoded.width, encoded.height = 1024, 350
        encoded.pix_fmt = "yuv420p"
        for t, views in frames.items():
            goal = scores[a["run"], t]
            label = f"Recorded Teacher film | {axis} | {row['selection']}"
            page = Image.new("RGB", (1024, 350), "white")
            page.paste(panel(views, t, 512, label), (0, 0))
            pen = ImageDraw.Draw(page)
            values = [float(goal[f"{axis}_{field}_deg"]) for field in ("teacher", "model", "source_measured")]
            scored = int(row["start"]) <= t < int(row["stop"])
            caption = (f"Joint goals (deg)      Teacher {values[0]:+7.2f}       model {values[1]:+7.2f}"
                       f"       keep measured pose {values[2]:+7.2f}      plan from {goal['source_frame']}"
                       + ("      SCORED INTERVAL" if scored else ""))
            pen.text((10, 315), caption, fill="#a82222" if scored else "#162439")
            for packet in encoded.encode(av.VideoFrame.from_image(page)):
                out.mux(packet)
        for packet in encoded.encode():
            out.mux(packet)
    with av.open(str(HERE / row["clip"])) as checked:
        stream = checked.streams.video[0]
        assert stream.frames == hi - lo and stream.average_rate == 50
        assert sum(1 for _ in checked.decode(stream)) == hi - lo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("review", "clips"))
    args = parser.parse_args()
    with ANNOTATIONS.open(encoding="utf-8-sig") as f:
        held = {a["run"]: a for a in csv.DictReader(f) if a["split"] == "held_out"}
    assert set(held) == set(REVIEW_FRAMES)
    if args.mode == "review":
        for item in held.values():
            review(item)
    else:
        with (HERE / "aligned_frames.csv").open(encoding="utf-8-sig") as stream:
            scores = {(r["run"], int(r["frame"])): r for r in csv.DictReader(stream)}
        with (HERE / "worst_segments.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                # The camera is the recorded Teacher trajectory throughout.
                clip(held[row["run"]], row, scores)
