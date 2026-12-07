"""One supervised I-P pilot or frozen comparison; uses the existing B601 Owner."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
FROZEN=ROOT/"outputs/force_rl/offline_freeze_20261110_01/frozen"
sys.path[:0]=[str(ROOT/"examples/force_teacher"),str(ROOT/"src"),str(OUT)]
import draccus
from b601_session import SessionController
from b601_supervised_bench import run as review_existing
from session_helpers import run_with_preflight,wait_snapshot,wait_command,row_info
from lerobot.force_control.tuning import build_config
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration

EXPECTED=json.loads((FROZEN/"effective_runtime_config.json").read_bytes())
BALANCED_SHA="5a521a196d847307b2c9347745aaff3ff5a408377899e62274dfced23528e884"
FORMAL=((5,180),(3,60),(10,15),(1,45),(10,15),(1,45),(10,15),(1,45))
PILOT=((5,30),(3,30),(10,15),(1,45))
LOG=None


def emit(event,**data):
    record={"event":event,"local_time":datetime.now(timezone(timedelta(hours=8))).isoformat(),**data}
    line=json.dumps(record,ensure_ascii=True,allow_nan=False)
    print(line,flush=True)
    if LOG:
        with LOG.open("a",encoding="utf-8") as f:f.write(line+"\n")


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def check_config(cfg,kp,ki):
    cfg=copy.deepcopy(cfg)
    # draccus adds the registered type discriminator; the recorded dataclass manifest omits it.
    kind=cfg["sensors"]["gripper_force"].pop("type",None)
    if kind not in (None,"x518"):raise ValueError("Unexpected sensor type")
    for key in ("safety","runtime","sensors","b601"):
        if cfg[key]!=EXPECTED[key]:
            raise ValueError(f"Frozen {key} mismatch; no hardware start")
    teacher=copy.deepcopy(EXPECTED["teacher"])
    teacher.update(kp_deg_per_N=kp,ki_deg_per_N_s=ki)
    if cfg["teacher"]!=teacher:raise ValueError("Unexpected Teacher parameter change")


def active(session):
    snap=session.snapshot();row=snap.telemetry
    if (OUT/"STOP").exists():raise RuntimeError("operator_stop_file")
    if snap.state!="running" or row.get("phase")=="FAULT":
        raise RuntimeError(f"Session stopped: {row.get('failure_reason') or snap.error or snap.message}")
    rl=row.get("rl",{})
    if rl.get("request_error") or rl.get("learner_error"):raise RuntimeError(str(rl))
    if rl.get("actor_updates_enabled") or any(rl.get("learner",{}).get(k,0) for k in ("updates","actor_updates")):
        raise RuntimeError("Unexpected learner updates during frozen evaluation")
    if row.get("clip_flags") or row.get("safety_override"):raise RuntimeError("unexpected_safety_intervention")
    u=row.get("u_label_deg_s")
    if u is not None and not math.isfinite(u):raise RuntimeError("nonfinite_action")
    return row


def hold_initial(session):
    request=session.request("target",{"value":5.})
    wait_snapshot(session,lambda s:s.telemetry.get("force_target_effective_N")==5.,10,request=request,active=True)
    until=time.monotonic()+25;since=None;last=None;count=0
    while time.monotonic()<until:
        r=active(session);stamp=r.get("decision_anchor_ns")
        if stamp!=last:
            if r.get("force_valid") and r.get("feedback_valid") and abs(r["force_mean_N"]-5)<=.1:
                since=stamp if since is None else since;count+=1
                if stamp-since>=3e9:
                    emit("initial_5N_preview_gate",duration_s=(stamp-since)/1e9,observations=count,**row_info(r));return
            else:since=None;count=0
            last=stamp
        time.sleep(.025)
    raise TimeoutError("Initial 5N did not remain within 0.1N for 3s; do not launch sequence")


def evaluate(session,controller,targets):
    command="evaluate_ip" if controller=="ip" else "evaluate_sac"
    model=None if controller=="ip" else "deploy:"+BALANCED_SHA[:12]
    r=wait_command(session,command,lambda r:r.get("rl",{}).get("evaluation_index")==0)
    emit("evaluation_started",controller=controller,**row_info(r))
    last=-1;next_report=time.monotonic();deadline=time.monotonic()+15*len(targets)+25
    while time.monotonic()<deadline:
        r=active(session);info=r["rl"];index=info.get("evaluation_index")
        if info.get("requested_stage")=="ip" and index is None:
            if last!=len(targets)-1:raise RuntimeError("Schedule ended early")
            emit("evaluation_complete",**row_info(r));return
        if info.get("requested_stage")!=command or info.get("model")!=model:raise RuntimeError("Controller/model changed unexpectedly")
        if index!=last:
            if index!=last+1 or r["force_target_effective_N"]!=targets[index]:raise RuntimeError("Target sequence mismatch")
            last=index;emit("evaluation_segment",elapsed_schedule_s=index*15,**row_info(r))
        if time.monotonic()>=next_report:
            emit("progress",force_left_N=r.get("force_left_N"),force_right_N=r.get("force_right_N"),
                 command_deg_s=r.get("u_label_deg_s"),force_age_ms=r.get("force_age_ns",0)/1e6,**row_info(r))
            next_report=time.monotonic()+20
        time.sleep(.025)
    raise TimeoutError("Evaluation did not complete in scheduled window")


def main(args):
    global LOG
    folder=OUT/args.run_id
    if folder.exists():raise ValueError("Run ID already exists; use a new ID")
    folder.mkdir();LOG=folder/"events.jsonl"
    if (OUT/"STOP").exists():raise RuntimeError("STOP file exists")
    actor=FROZEN/"balanced/deployment.pt";bc=FROZEN/"balanced/training/bc.pt"
    if digest(actor)!=BALANCED_SHA:raise ValueError("Balanced B hash changed")
    final_ip_sha=None
    if args.formal:
        final_path=OUT/"final_ip.json"
        final=json.loads(final_path.read_bytes());final_ip_sha=digest(final_path)
        if final_ip_sha!=(OUT/"final_ip.sha256").read_text().strip():raise ValueError("I-P freeze hash changed")
        if (args.kp,args.ki)!=(final["teacher"]["kp_deg_per_N"],final["teacher"]["ki_deg_per_N_s"]):raise ValueError("Formal I-P gains differ from frozen baseline")
    op=json.loads((FROZEN/"balanced/operator_settings.json").read_bytes())
    op["values"].update(kp_deg_per_N=str(args.kp),ki_deg_per_N_s=str(args.ki))
    operator=folder/"operator_settings.json";operator.write_text(json.dumps(op,indent=2),encoding="utf-8")
    settings=json.loads((FROZEN/"balanced/session_settings.json").read_bytes())
    plateaus=FORMAL if (args.formal or args.qualification) else PILOT
    targets=[n for n,duration in plateaus for _ in range(duration//15)]
    settings["session"].update(evaluation_targets_N=targets,evaluation_hold_s=15.,evaluation_rounds=1)
    (folder/"session_settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    plan=dict(run_id=args.run_id,controller=args.controller,formal=args.formal,qualification=args.qualification,plateaus=plateaus,
        schedule=targets,hold_s=15,model=None if args.controller=="ip" else "deploy:"+BALANCED_SHA[:12],
        weights_frozen=True,balanced_sha256=BALANCED_SHA,ip_final_config_sha256=final_ip_sha,kp=args.kp,ki=args.ki,deadband_N=.03,
        reset_confirmation=args.reset_note,operator_confirmed=args.operator_confirmed,
        initial_gate_note="Preview gate online; complete 400Hz Raw last-3s gates verified after recording; gate failures retained.")
    (folder/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    def reviewed(output,*,reviewed_config):
        doc=json.loads(Path(reviewed_config).read_bytes());check_config(doc["config"],args.kp,args.ki)
        emit("effective_config_matches_freeze",kp=args.kp,ki=args.ki)
        return review_existing(output,reviewed_config=reviewed_config)
    session=SessionController(settings_path=operator,calibration_path=op["calibration_file"],output_root=folder,
        gripper_only=True,services={"run_in_process":run_with_preflight,"review":reviewed})
    offline_config=build_config(op["values"],op["enabled"],B601GripperCalibration.load(op["calibration_file"]),folder/"pending",initial_mode="approach")
    check_config(draccus.encode(offline_config),args.kp,args.ki)
    if args.prepare_only:
        emit("offline_configuration_verified",no_hardware_opened=True);return
    if not args.operator_confirmed:raise ValueError("On-site supervisor/protection confirmation required")
    session.set_preview_enabled(False);session.start()
    try:
        wait_snapshot(session,lambda s:s.state=="disconnected",10)
        request=session.request("connect")
        snap=wait_snapshot(session,lambda s:s.state=="monitoring" and s.telemetry.get("joint_valid") and s.telemetry.get("force_valid"),20,request=request)
        samples=[];deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            snap=session.snapshot();r=snap.telemetry
            if snap.state!="monitoring" or r.get("joint_status_code")!=0 or not r.get("joint_valid") or not r.get("force_valid"):
                raise RuntimeError("Read-only preflight failed")
            if not -270<=r["q_measured_deg"]<=0:raise RuntimeError("Position outside preserved soft limits")
            if not samples or r["decision_anchor_ns"]!=samples[-1]["decision_anchor_ns"]:
                samples.append({k:r.get(k) for k in ("decision_anchor_ns","joint_status_code","q_measured_deg","force_mean_N","force_left_N","force_right_N","force_valid","joint_valid","phase","joint_received_ns","force_timestamp_ns")})
            time.sleep(.05)
        (folder/"readonly_preflight.json").write_text(json.dumps(samples,indent=2),encoding="utf-8")
        emit("fresh_disabled_preflight_passed",samples=len(samples),last=samples[-1],exit_confirmed=snap.exit_confirmed)
        request=session.request("start",{"mode":"approach","confirmed":True,
            "rl":{"settings":settings,"object_id":"bottle","bc_checkpoint":str(bc),"deployment_checkpoint":str(actor)}})
        snap=wait_snapshot(session,lambda s:s.state=="running" or bool(s.log_path),205,request=request)
        if snap.state!="running":raise RuntimeError(f"Startup stopped: {snap.error or snap.message}")
        wait_snapshot(session,lambda s:s.telemetry.get("phase")=="FORCE_TRACK" and (s.telemetry.get("force_mean_N") or 0)>=4.5,15,active=True)
        if args.controller=="balanced":
            wait_command(session,"shadow_bc",lambda r:r.get("rl",{}).get("shadow_bc_verified"))
            wait_command(session,"bc",lambda r:r.get("rl",{}).get("bc_submitted"))
            wait_command(session,"shadow",lambda r:r.get("rl",{}).get("shadow_deployment_verified"))
            wait_command(session,"ip",lambda r:r.get("rl",{}).get("requested_stage")=="ip")
        hold_initial(session)
        evaluate(session,args.controller,targets)
        request=session.request("rl_command",{"value":"finish"});emit("finish_requested_no_extra_motion")
        snap=wait_snapshot(session,lambda s:bool(s.log_path) and s.state=="disconnected",180,request=request)
        result=json.loads(Path(snap.log_path).read_bytes());shutdown=result["shutdown_evidence"]
        terminal=dict(result=str(snap.log_path),state=snap.state,exit_confirmed=snap.exit_confirmed,
            disabled_feedback_observed=shutdown["fault_disposition"]["disabled_feedback_observed"],
            transport_closed=shutdown["transport_closed"],errors=result["errors"])
        (folder/"terminal.json").write_text(json.dumps(terminal,indent=2),encoding="utf-8");emit("terminal",**terminal)
        if not terminal["disabled_feedback_observed"] or not terminal["transport_closed"] or result["errors"]:
            raise RuntimeError("Clean disabled shutdown not verified")
    except BaseException as exc:
        emit("session_problem",error=repr(exc));session.stop()
        until=time.monotonic()+120
        while time.monotonic()<until:
            snap=session.snapshot()
            if snap.state in {"disconnected","recovery_required"}:
                terminal=dict(result=str(snap.log_path) if snap.log_path else None,state=snap.state,
                    exit_confirmed=snap.exit_confirmed,errors=list(snap.result_errors),runner_error=repr(exc))
                (folder/"terminal.json").write_text(json.dumps(terminal,indent=2),encoding="utf-8");emit("terminal",**terminal);break
            time.sleep(.05)
        raise
    finally:
        session.close()
        while not session.closed:time.sleep(.05)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True);p.add_argument("--controller",choices=("ip","balanced"),required=True)
    p.add_argument("--kp",type=float,default=2.5);p.add_argument("--ki",type=float,default=12.)
    p.add_argument("--formal",action="store_true");p.add_argument("--qualification",action="store_true");p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--operator-confirmed",action="store_true");p.add_argument("--reset-note",required=True)
    main(p.parse_args())
