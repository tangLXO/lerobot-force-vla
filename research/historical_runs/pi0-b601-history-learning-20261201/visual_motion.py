"""Quantify movement of the wrist view versus the final pre-opening view to aid visual annotation."""

import csv

import av
import cv2
import numpy as np

from review_video import CORPUS, REVIEW, entries, sheet

cv2.setNumThreads(1)


def ref_motion(e):
    release = e["exit_force_track_frame_indices"][0]
    probe = range(release - 125, release + 13)
    images = {}
    with av.open(str(CORPUS / e["root"] / e["videos"]["wrist"][0])) as video:
        for i, frame in enumerate(video.decode(video.streams.video[0])):
            if i in probe:
                images[i] = frame.to_ndarray(format="gray")
            if i >= probe.stop - 1:
                break
    ref = images[release - 3]
    mask = np.full(ref.shape, 255, np.uint8)
    h, w = mask.shape
    mask[int(h * 0.47) :, int(w * 0.23) : int(w * 0.70)] = 0
    mask[int(h * 0.83) :] = 0
    corners = cv2.goodFeaturesToTrack(ref, 160, 0.015, 8, mask=mask)
    rows = []
    for t, img in images.items():
        v, good, _ = cv2.calcOpticalFlowPyrLK(
            ref, img, corners, None, winSize=(23, 23), maxLevel=3
        )
        back, valid, _ = cv2.calcOpticalFlowPyrLK(
            img, ref, v, None, winSize=(23, 23), maxLevel=3
        )
        ok = (
            (good[:, 0] > 0)
            & (valid[:, 0] > 0)
            & (np.linalg.norm((back - corners)[:, 0], axis=1) < 0.9)
        )
        delta = np.linalg.norm((v - corners)[ok, 0], axis=1)
        rows.append(
            (t, len(delta), float(np.median(delta)) if len(delta) >= 12 else np.nan)
        )
    return rows


if __name__ == "__main__":
    full = []
    for key, e in entries.items():
        end = e["exit_force_track_frame_indices"][0]
        rows = ref_motion(e)
        cs = {}
        for threshold in (5, 3, 2, 1):
            above = [
                i
                for i, n, z in rows
                if i < end and (not np.isfinite(z) or z > threshold)
            ]
            cs[threshold] = max(above, default=end - 126) + 1
        print(key, end, cs, flush=True)
        full.extend((key, *v) for v in rows)
        picks = sorted(
            {
                end - 55,
                end - 36,
                end - 25,
                end - 15,
                end - 8,
                end - 3,
                end - 1,
                end,
                end + 8,
                end + 12,
                max(end - 85, cs[3] - 4),
                max(end - 85, cs[3] + 3),
            }
        )
        sheet(
            key,
            picks,
            "placement",
            width=240,
            cols=6,
            front_box=(220, 180, 465, 385),
            wrist_box=(70, 20, 605, 460),
        )
    with (REVIEW / "wrist_reference_motion.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "run",
                "frame",
                "tracked_background_points",
                "median_motion_from_preopen_px",
            ]
        )
        wr.writerows(full)
