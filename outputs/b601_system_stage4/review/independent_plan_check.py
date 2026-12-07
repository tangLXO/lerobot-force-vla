"""Independent replay and counterexamples for the stage-four no-motor candidate."""

import json
import sys
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path.insert(0, str(REPO / "examples/force_teacher"))
from b601_replay_owner import Trial
from b601_system import RUNS, SystemConsumer
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, AsyncExecution, Attempt, Decision, Observation
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker
from lerobot.robots.rebot_b601_follower.control_protocol import B601JointCommandProfile, encode_position


def wire_names(trial):
    meta, ann = trial.meta, trial.annotation
    directory = RUNS.parent / "data/b601_demos" / ann["root"]
    with (directory / meta["files"]["control"]["path"]).open("rb") as stream:
        control = {r["tick_id"]: r for r in map(json.loads, stream)}
    profiles = {p["name"]: B601JointCommandProfile(**p) for p in trial.cfg["b601"]["control"]["profiles"][:-1]}
    gaps = {k: [] for k in profiles}
    source_errors = {k: [] for k in profiles}
    order_bad = 0
    for f in trial.frames:
        r = control[f["control_tick_id"]]
        feedback = {j["name"]: j for j in f["joint_feedback"]}
        if tuple(feedback) != tuple(meta["joint_names"]):
            order_bad += 1
        receipts = {j["name"]: j for j in r["per_joint_results"]}
        for i, (axis, profile) in enumerate(profiles.items()):
            j = receipts[axis]
            motor_id, mapping = trial.maps[axis]
            q = feedback[axis]["position_deg"]
            source_errors[axis].append(abs(q - f["state_deg"][i]))
            encoded = encode_position(motor_id, j["candidate_deg"], q, profile, mapping)
            gaps[axis].append(abs(encoded.wire_position_deg - j["submitted_deg"]))
    return dict(
        axis_receipts=len(trial.frames) * 6, unordered_feedback_frames=order_bad,
        max_source_joint_vs_frame_deg={axis: max(v) for axis, v in source_errors.items()},
        max_reencoded_wire_vs_teacher_deg={axis: max(v) for axis, v in gaps.items()},
    )


def training_offsets():
    record=json.loads((REPO/"outputs/b601_system_stage4/system/tracking_calibration.json").read_bytes())
    with (RUNS/"pi0-b601-history-learning-20261201/annotations.csv").open(encoding="utf-8-sig") as fp:
        declared=list(csv.DictReader(fp))
    samples, by_run, by_phase = {}, {}, {}
    for row in declared:
        tr=Trial(RUNS,row["run"])
        directory = RUNS.parent/"data/b601_demos"/row["root"]
        with (directory/tr.meta["files"]["control"]["path"]).open("rb") as fp:
            ctrl={r["tick_id"]:r for r in map(json.loads,fp)}
        delta=[]
        for frame in tr.frames:
            r=ctrl[frame["control_tick_id"]]
            measured={s["name"]:s["position_deg"] for s in r["joint_snapshot"]["joints"]}
            val=np.asarray([r["submitted_action"][a+".pos"]-measured[a] for a in tr.meta["joint_names"][:-1]])
            delta.append(val)
            if row["split"]=="train":
                by_phase.setdefault(r["phase"],[]).append(val)
        values=np.stack(delta)
        by_run[row["run"]]={"split":row["split"],"n":len(values),"median":np.median(values,axis=0).tolist()}
        if row["split"]=="train":
            samples[row["run_uid"]]=values
    all_values=np.concatenate(list(samples.values()))
    median=np.median(all_values,axis=0)
    residual=float(abs(all_values-median).max())
    np.testing.assert_allclose(median,record["command_minus_measured_deg"],atol=1e-10)
    assert abs(residual-record["training_max_detrended_absolute_error_deg"])<1e-10
    return {"training_rows":len(all_values),"exact_offset":median.tolist(),"max_detrended":residual,
            "min_axis_observed_command_minus_measured":all_values.min(axis=0).tolist(),
            "max_axis_observed_command_minus_measured":all_values.max(axis=0).tolist(),
            "run_medians":by_run,"training_medians_by_phase":{k:np.median(v,axis=0).tolist() for k,v in by_phase.items()}}


T = PERIOD_NS
scope = Attempt("task", 1, "g", 0, "bottle")


def queue():
    return AsyncExecution(scope, grant_age_ns=10*T, release_age_ns=10*T)


def rig(offset=None, lead=None):
    q = queue()
    tr = LocalArmTracker(q, [{"minimum_deg":-90, "maximum_deg":90}]*6, feedback_age_ns=50_000_000,
                         decision_age_ns=T, ttl_ns=10*T, command_offset_deg=offset, measured_lead_deg=lead)
    q.observe(Observation(scope,0,T,(0.,)*6),T)
    q.offer_arm(ArmReply(scope,0,T,"absolute", ((0.,)*6,) + ((6.,)*6,)*49),T)
    return q,tr


def tracking_bound(offset, lead):
    q,tr = rig(offset, lead)
    c,_ = tr.propose(T,ArmFeedback((0.,)*6,(T-1,)*6,(1,)*6))
    assert tr.finish(c,c.positions,T)
    c,why = tr.propose(2*T,ArmFeedback((4.,)*6,(2*T-1,)*6,(2,)*6))
    return dict(disposition=why, first_command=c.positions[0] if c else None)


def challenge():
    result = {"bound_controls": [tracking_bound(v,l) for l in (None,20.) for v in (None,(0.,)*6)]}
    c_values = []
    for measured in (5.,6.):
        q, tr = rig()
        now = 15*T
        f = ArmFeedback((measured,)*6,(now-1,)*6,(1,)*6)
        c,_ = tr.propose(now,f)
        c_values.append(dict(same_remote_source=c.slot.source.captured_ns, local_command=c.positions[0],
                             expiry=c.expires_ns, after_expiry=tr.valid_for_submit(c,c.expires_ns+1,f),
                             retained_after_failed_commit=tr.finish(c,None,c.expires_ns+1)))
        assert not q.plan_current(c.slot, c.expires_ns+1)
    result["old_reference_fresh_local_pose"] = c_values
    for key, observed,edge in [("grant_arrived_after_threshold","bottle",2*T),("explicit_wrong_object","plush",4*T),("unidentified_contact",None,4*T)]:
        q,_=rig()
        q.offer_decision(Decision(scope,0,"grasp",True),3*T)
        result[key]=q.contact(4*T,observed_object=observed,edge_ns=edge)
    for dynamic in (False,True):
        q,tr = rig()
        tr.source_reference=dynamic
        q.observe(Observation(scope,1,2*T,(0.,)*6),2*T)
        q.offer_arm(ArmReply(scope,1,2*T,"absolute",((80.,)*6,)*50),2*T)
        c,r=tr.propose(2*T,ArmFeedback((0.,)*6,(2*T,)*6,(2,)*6))
        result["large_constant_reference_"+str(dynamic)]={"status":r,"command_deg":c.positions[0] if c else None}
    return result


def packet_probe(trial):
    result={}
    with TemporaryDirectory() as work:
        scope = Attempt("test",0,"g",0,trial.meta["config"]["object_id"])
        t=trial.frames[0]["decision_anchor_ns"]
        def instance():
            obj=SystemConsumer(trial,scope,work)
            obj.offset=0
            msg={"attempt":vars(scope),"sequence":0,"source_ns":t,"source_joints_deg":trial.frames[0]["state_deg"][:6]}
            obj._observe(msg,t)
            return obj,dict(**msg,returned_ns=t,delta_arm_deg=[[0.]*6]*50,
                target_force_N=5.,grasp_authorization_probability=1.,release_permission_probability=0.)
        for tag, change in [("wrong_task",{"attempt":{**vars(scope),"revision":99}}),("wrong_source",{"source_ns":t-1}),
                            ("invalid_target",{"target_force_N":float("nan")}),("missing_release",{}),
                            ("negative_prob",{"grasp_authorization_probability":-1.})]:
            obj,reply=instance()
            if tag=="missing_release":
                del reply["release_permission_probability"]
            reply.update(change)
            try: status=obj._receive(reply,t)
            except (ValueError,KeyError,TypeError,RuntimeError) as e: status=type(e).__name__+": "+str(e)
            result[tag]={"status":status, "plan_available": obj.queue.arm_at(t) is not None,
                         "phase":obj.queue.phase, "grasp_live":obj.events.grasp_allowed(t), "stop":obj.stop}
        obj,reply=instance()
        obj._receive(reply,t)
        fresh={**reply,"sequence":1,"source_ns":trial.frames[1]["decision_anchor_ns"],"source_joints_deg":trial.frames[1]["state_deg"][:6]}
        now=fresh["source_ns"]
        obj._observe(fresh,now)
        fresh.update(returned_ns=now,grasp_authorization_probability=0.)
        result["later_low_grasp_probability"]={"status":obj._receive(fresh,now),"prior_grant_live":obj.events.grasp_allowed(now)}
        obj.local_event("withdraw_grasp",now)
        result["explicit_withdrawal"]={"grant_live":obj.events.grasp_allowed(now)}
        obj.local_event("task_cancelled",now)
        result["cancel"]={"plan_available":obj.queue.arm_at(now) is not None,"phase":obj.queue.phase}
        obj,reply=instance()
        obj._receive(reply,t)
        obj._observe(fresh,now)
        broken={**fresh,"target_force_N":float("nan")}
        status=obj._receive(broken,now)
        current=obj.queue.arm_at(now)
        result["bad_newer_preserves_healthy_plan"]={"status":status,"retained_sequence":None if current is None else current.source.sequence,
                                                    "previous_grant_live":obj.events.grasp_allowed(now)}
        device=obj.owner.runtime.device
        device.bind_io_owner()
        device.frame=trial.frames[0]
        device.offset=0
        device.clock=lambda:t
        snap=device.read_joint_snapshot(tuple(trial.meta["joint_names"]),deadline_ns=t+100)
        axis=trial.meta["joint_names"][0]
        for delta in (-1,0,1):
            stamps=iter([t,t+100+delta])
            device.clock=lambda:next(stamps)
            try:
                r=device.send_joint_positions_partial({axis:trial.frames[0]["action_deg"][0]},feedback_snapshot=snap,deadline_ns=t+100)
                disposition="submitted" if r.all_submitted else "failed"
            except RuntimeError as exc:
                disposition=str(exc)
            result[f"in_memory_encode_at_deadline_{delta:+d}ns"]=disposition
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    trials=[Trial(RUNS,k) for k in ("7816e7b8","9d6d8602")]
    result={"source_sha256":{str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (REPO/"src/lerobot/force_control/local_arm_plan.py",REPO/"examples/force_teacher/b601_system.py",
             REPO/"examples/force_teacher/b601_replay_owner.py")},
            "wire":{tr.annotation["run"]:wire_names(tr) for tr in trials},"training_offsets":training_offsets(),
            "local":challenge(),"messages":packet_probe(trials[0])}
    (OUT/"independent_plan_check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result["messages"],indent=2))
