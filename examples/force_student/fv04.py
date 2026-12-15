"""FV04 offline entry point. No subcommand opens a serial port or enables a motor."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fv04_bench import ROOT, compare_classics, revision, tune_adaptive
from fv04_data import recorded, synthetic
from fv04_train import METHODS, Schedule, fit_check, replay, run_pair

from lerobot.force_student.fv04 import ABLATIONS, NORMALIZATION, RELATIVE, SHARED


def names(methods, seeds):
    return [(method, seed, f"{method}_s{seed}") for seed in seeds for method in methods]


def training(args):
    """Launch independent CPU processes with a single Torch thread and no shared optimizer."""
    base = args.root / args.experiment / args.source
    base.mkdir(parents=True, exist_ok=True)
    directory = args.root / "data" / args.source
    jobs = names(args.methods, args.seeds)
    if len({name for _, _, name in jobs}) != len(jobs):
        raise ValueError("Duplicate model run")
    if args.jobs == 1 and len(jobs) == 1:
        method, seed, key = jobs[0]
        cfg = Schedule(
            method, seed, args.lr, sampling=args.sampling, wd=args.wd, normalization=args.normalization
        )
        run_pair(directory, base / key, cfg, resume=args.resume, until=args.until)
        return

    def launch(job):
        method, seed, key = job
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "train",
            "--root",
            str(args.root),
            "--source",
            args.source,
            "--experiment",
            args.experiment,
            "--methods",
            method,
            "--seeds",
            str(seed),
            "--sampling",
            args.sampling,
            "--lr",
            str(args.lr),
            "--wd",
            str(args.wd),
            "--normalization",
            args.normalization,
            "--jobs",
            "1",
        ]
        if args.resume:
            command += ["--resume"]
        if args.until:
            command += ["--until", str(args.until)]
        print("Launching", key, flush=True)
        with (base / f"{key}.log").open("a", encoding="utf8") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
            )
        print("Return", key, result.returncode, flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        codes = list(pool.map(launch, jobs))
    if any(codes):
        raise RuntimeError(f"Failed training runs: {[j[-1] for j, c in zip(jobs, codes, strict=True) if c]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "fit-check", "train", "replay", "tune-adaptive", "classics"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--recordings", type=Path)
    p.add_argument(
        "--source",
        choices=[
            "pilot",
            "sim",
            "family",
            "adaptive",
            "recovery",
            "new",
            "workspace",
            "archive",
            "open_fixed",
            "open_adaptive",
            "open_b",
            "supported_teacher_25",
        ],
        default="sim",
    )
    p.add_argument("--experiment", default="main")
    p.add_argument("--normalization", choices=[NORMALIZATION, SHARED, RELATIVE], default=NORMALIZATION)
    p.add_argument("--methods", choices=METHODS + ABLATIONS, nargs="+", default=METHODS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--sampling", choices=["shuffle", "balanced"], default="shuffle")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", type=int, help="Pause after the next validation at or above this epoch")
    args = p.parse_args()
    args.root = args.root.resolve()
    directory = args.root / "data" / args.source
    if not args.experiment or not all(c.isalnum() or c in "_-" for c in args.experiment):
        p.error("Use a run identifier, not a path")
    print(
        json.dumps({"revision": revision(), "entry": str(ROOT), "args": vars(args)}, default=str), flush=True
    )
    if args.action == "prepare":
        if directory.exists():
            raise FileExistsError(directory)
        if args.source == "pilot":
            if args.recordings is None:
                p.error("Specify --recordings for the immutable desktop dataset root")
            recorded(args.recordings, directory)
        elif args.source == "archive":
            from fv04_archive import prepare as prepare_archive

            if args.recordings is None:
                p.error("Specify --recordings for the historical recordings")
            prepare_archive(args.recordings, directory)
        elif args.source in ("open_fixed", "open_adaptive", "open_b"):
            raise ValueError("Prepare paired sources together using fv04_fast.py prepare")
        elif args.source == "workspace":
            from fv04_workspace import prepare

            prepare(args.root)
        elif args.source == "supported_teacher_25":
            raise ValueError("Use fv04_static_data.py to validate the D placements")
        elif args.source == "new":
            raise ValueError("Prepare the new-grasp manifest with fv04_recordings.py")
        else:
            synthetic(args.root, directory, source=args.source)
    elif args.action == "fit-check":
        key = args.source + {NORMALIZATION: "", SHARED: "_shared", RELATIVE: "_relative"}[args.normalization]
        fit_check(directory, args.root / "data" / f"{key}_fit.json", normalization=args.normalization)
    elif args.action == "train":
        training(args)
    elif args.action == "replay":
        for _, _, name in names(args.methods, args.seeds):
            replay(directory, args.root / args.experiment / args.source / name)
    elif args.action == "tune-adaptive":
        tune_adaptive(args.root)
    elif args.action == "classics":
        compare_classics(args.root)


if __name__ == "__main__":
    main()
