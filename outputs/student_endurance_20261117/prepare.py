"""Prepare separate bounded test settings; never connect to hardware."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
base=json.loads((ROOT/'outputs/seven_axis_student_20261117/desktop_settings.json').read_text())
for name,seconds in (('endurance',180),('recovery',60)):
    document=json.loads(json.dumps(base))
    document['values']['max_run_time_s']=str(seconds)
    document['enabled']['duration']=True
    output=OUT/(name+'_settings.json')
    output.write_text(json.dumps(document,indent=2,ensure_ascii=False),encoding='utf-8')
    changed=[k for k in base['values'] if document['values'][k]!=base['values'][k]]
    assert changed==['max_run_time_s'],changed
    print(name,seconds,changed)
model=ROOT/'outputs/student_closed_loop_20261117/paired_finetune/force.pt'
assert hashlib.sha256(model.read_bytes()).hexdigest()=='1a3fcc2e3de085c84886f5a4137a2a026814e8dcbb5c737cbedc4cf61646249d'
print('same force-aware model verified; no hardware opened')
