"""Decode and validate both archived video streams for every eligible B601 episode on CPU."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from audit_windows import CAMERAS, CORPUS, INDEX, OUTPUT, digest, read_json, read_table, write_json


def decode_video(corpus, entry, camera):
    """Actually decode each selected RGB frame and match its stream PTS to the saved index."""
    root = corpus / entry["root"]
    info = read_json(root / "meta/info.json")
    column = "observation.images." + camera
    feature = info["features"][column]
    cols = [
        f"videos/{column}/{key}" for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    meta = read_table(root, "meta/episodes", ["episode_index", *cols]).to_pylist()
    (episode,) = [row for row in meta if row["episode_index"] == entry["episode_index"]]
    chunk, file_index, start, stop = (episode[key] for key in cols)
    path = info["video_path"].format(video_key=column, chunk_index=chunk, file_index=file_index)
    assert entry["videos"][camera] == [path]
    start, stop = Fraction(str(start)), Fraction(str(stop))
    assert (stop - start) * info["fps"] == entry["frames"]
    selected = {0, entry["frames"] // 2, entry["frames"] - 1}
    checks, count = [], 0
    with av.open(str(root / path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 3
        assert stream.average_rate == info["fps"]
        time_base = str(stream.time_base)
        for frame in container.decode(stream):
            stamp = frame.pts * frame.time_base
            if not start <= stamp < stop:
                continue
            assert stamp == start + Fraction(count, info["fps"]), (path, count, stamp)
            pixels = frame.to_ndarray(format="rgb24")
            assert pixels.dtype == np.uint8 and list(pixels.shape) == feature["shape"]
            if count in selected:
                checks.append(
                    {
                        "frame_index": count,
                        "pts": frame.pts,
                        "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
                        "mean_rgb": pixels.mean((0, 1)).round(3).tolist(),
                    }
                )
            count += 1
        assert count == entry["frames"] and len(checks) == 3
        codec = stream.codec_context.name
    return {
        "run_uid": entry["run_uid"],
        "camera": camera,
        "path": entry["root"] + "/" + path,
        "frames": count,
        "shape_hwc": feature["shape"],
        "pts_time_base": time_base,
        "codec": codec,
        "video_file_sha256": digest(root / path),
        "checks": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    entries = read_json(args.index)["episodes"]
    jobs = [(entry, camera) for entry in entries for camera in CAMERAS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda job: decode_video(args.corpus, *job), jobs))
    with (args.output / "windows.csv").open(encoding="utf-8", newline="") as f:
        run_uids = {r["run_uid"] for r in csv.DictReader(f)}
    assert run_uids == {r["run_uid"] for r in results}
    write_json(
        args.output / "video_decode.json",
        {
            "decoder": "CPU PyAV, every RGB frame decoded from its indexed episode range",
            "pyav_version": av.__version__,
            "index_sha256": digest(args.index),
            "window_csv_sha256": digest(args.output / "windows.csv"),
            "streams": results,
            "total_decoded_rgb_frames": sum(r["frames"] for r in results),
        },
    )
    print(f"Verified {len(results)} indexed streams and {sum(r['frames'] for r in results)} RGB frames.")
