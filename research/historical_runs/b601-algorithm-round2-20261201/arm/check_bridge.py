"""Feed stored joint targets to the current deployment bridge with a recording-only Owner."""

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.async_inference.helpers import TimedAction
from lerobot.force_control.policy_bridge import OwnerPolicyBridge


class RecordingOwner:
    def submit_arm_intent(self, action, **timing):
        self.last = (action, timing)


def run():
    here = Path(__file__).resolve().parent
    queue = here.parents[1] / "b601-execution-replay-20261201"
    count = 0
    recorder = RecordingOwner()
    bridge = OwnerPolicyBridge(recorder, {}, None, checkpoint="audit-only")
    for path in sorted(queue.glob("joint_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            names = data["joint_names"].tolist()
            assert list(bridge.action_features) == names
            for t,(value,src) in enumerate(zip(data["current"], data["source_frame"], strict=True)):
                # These identifiers exercise metadata propagation only.
                meta = {"source_capture_ns":int(src+1), "owner_epoch":1}
                message = TimedAction(t/50,t,torch.from_numpy(value),metadata=meta)
                action = bridge.consume(message)
                assert action == recorder.last[0] and list(action) == names
                np.testing.assert_array_equal(list(action.values()),value)
                assert recorder.last[1]["metadata"]["policy_sequence"] == t
                count += 1
    assert count == 2667
    path=Path(inspect.getfile(OwnerPolicyBridge))
    result={"mapped_frames":count,"joints":len(names),"order":names,"max_abs_error_deg":0,
            "bridge_path":str(path),"bridge_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "consumer":"in-memory recording Owner only; no owner safety, motion or device calls"}
    (here/"bridge_check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    run()
