"""Read-only numerical checks of a possible repositioning fix using archived physical degrees."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"b601-offline-batch1-20261201"/"arm"/"aligned_frames.csv"
AXES=("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_yaw","wrist_roll")

def main():
    with OLD.open(encoding="utf-8-sig") as stream:
        rows=list(csv.DictReader(stream))
    summary={}
    for uid in sorted({r["run"] for r in rows}):
        part=[r for r in rows if r["run"]==uid]
        origin=np.array([int(r["source_frame"]) for r in part])
        teacher,actual,measured=[
            np.array([[float(r[f"{ax}_{name}_deg"]) for ax in AXES] for r in part])
            for name in ("teacher","model","source_measured")]
        shape=actual-actual[origin]
        mae=lambda x:float(np.abs(x).mean())
        summary[uid]={"n":len(part),"raw_deg":mae(actual-teacher),"recenter_onto_measured_deg":mae(measured+shape-teacher),
                      "hold_measured_deg":mae(measured-teacher),
                      "shape_error_against_demonstrated_displacement_deg":mae(shape-(teacher-teacher[origin])),
                      "no_change_shape_error_deg":mae(teacher-teacher[origin])}
    (ROOT/"counterchecks.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary)

if __name__=="__main__": main()

