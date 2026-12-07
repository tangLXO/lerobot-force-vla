"""Preserve newly published policy files from this run without changing the originals."""
import hashlib
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[3] / "outputs/force_teacher_tuning/66ce5b40aea443b0974d2b4cf9160705/run"
DESTINATION = HERE / "hardware_snapshots"
DESTINATION.mkdir(exist_ok=True)


def preserve():
    for source in [RUN / "rl/resumed_actor.pt", *sorted((RUN / "rl").glob("actor_*.pt"))]:
        target = DESTINATION / source.name
        if target.exists():
            continue
        try:
            data = source.read_bytes()
            with target.open("xb") as output:
                output.write(data)
        except FileNotFoundError:
            continue
        print(source.name, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    while True:
        preserve()
        if (RUN / "result.json").exists():
            preserve()
            print("Run closed; snapshot preservation finished.", flush=True)
            break
        time.sleep(.3)
