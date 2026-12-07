"""Retain protection comparison, raw peaks and independent post-stop query."""
import json
import sys
import threading
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'examples/force_teacher'))
from b601_full_arm_recovery import query_disabled_arm
from lerobot.force_control.tuning import read_settings,parse_values
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS

uid='49269781d41e42e3920aedec9ad921e3'
base=ROOT/'outputs/force_teacher_tuning'
actual=json.loads((base/uid/'reviewed.json').read_text())['config']
original=json.loads((base/'1a24b381947649adba77335459de2567'/'reviewed.json').read_text())['config']
changes={k:[original['safety'][k],v] for k,v in actual['safety'].items() if original['safety'][k]!=v}
assert changes=={'max_run_time_s':[20.0,180.0]},changes
assert actual['b601']['control']==original['b601']['control']
assert actual['student']==original['student']
rows=[json.loads(s) for s in (base/uid/'run/stream/control.jsonl').read_text().splitlines()]
sent=[r for r in rows if r.get('send_status')=='submitted']
lo=sent[0]['tick_start_ns']; hi=rows[-1]['tick_start_ns']
peak_left=peak_right=peak_mean=float('-inf'); count=0
with (base/uid/'run/stream/raw_force.jsonl').open() as stream:
    for line in stream:
        r=json.loads(line)
        if not r['is_valid'] or not lo<=r['timestamp_ns']<=hi:continue
        left=r['values']['left.normal_force'];right=r['values']['right.normal_force']
        peak_left=max(peak_left,left);peak_right=max(peak_right,right);peak_mean=max(peak_mean,(left+right)/2);count+=1
values,enabled,calibration=read_settings(OUT/'endurance_settings.json')
v=parse_values(values,enabled)
arm=B601ArmCalibration.load(calibration,{j.name:j.motor_id for j in DEFAULT_B601_JOINTS})
post=query_disabled_arm(v['port'],arm,baudrate=v['baudrate'],mapping_budget_s=v['startup_budget_s'],
    feedback_budget_s=v['monitor_feedback_budget_ms']/1000,max_age_s=v['start_feedback_max_age_ms']/1000,stop=threading.Event())
(OUT/'post_disabled.json').write_text(json.dumps(post,indent=2),encoding='utf-8')
assert post['complete'],post
result=dict(safety_changes=changes,communication_unchanged=True,student_unchanged=True,
    raw_samples=count,raw_left_peak_N=peak_left,raw_right_peak_N=peak_right,raw_mean_peak_N=peak_mean,
    post_disabled_complete=post['complete'],terminal_send_status=rows[-1]['send_status'])
(OUT/'extra_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
