import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).parent
source=Path('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/stream/control.jsonl')
rows=[]
for line in source.open(encoding='utf-8'):
    r=json.loads(line)
    if r.get('send_status')=='submitted' and r.get('q_measured_deg') is not None and r.get('force_mean_N') is not None:
        rows.append(r)
q=np.array([r['q_measured_deg'] for r in rows])
command=np.array([r['q_sent_deg'] for r in rows])
force=np.array([r['force_mean_N'] for r in rows])
dt=np.array([r['dt_control_s'] for r in rows])
cut=int(.75*len(rows))
lead=command[:-1]-q[:-1]
dq=q[1:]-q[:-1]
valid=np.abs(lead)>.015
valid[cut:]=False
alpha=float(lead[valid]@dq[valid]/(lead[valid]@lead[valid]))
q0=float(q[:cut].mean())
x=np.column_stack([np.ones(len(q)),q-q0,(q-q0)**2,(q-q0)**3])
coefficient=np.linalg.lstsq(x[:cut],force[:cut],rcond=None)[0]
predicted=x@coefficient
model={'source':str(source.resolve()),'training_rows':cut,'validation_rows':len(rows)-cut,
       'alpha_20ms':alpha,'reference_q_deg':q0,'force_polynomial':coefficient.tolist(),
       'q_range_train':[float(q[:cut].min()),float(q[:cut].max())],
       'force_fit_train_MAE_N':float(np.abs(predicted[:cut]-force[:cut]).mean()),
       'force_fit_validation_MAE_N':float(np.abs(predicted[cut:]-force[cut:]).mean()),
       'one_tick_q_validation_MAE_deg':float(np.abs(q[cut+1:]-q[cut:-1]-alpha*lead[cut:]).mean()),
       'note':'Offline identified approximation from one bottle session. Not a calibrated hardware model or independent physical acceptance.'}
(ROOT/'plant_identification.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
print(json.dumps(model,indent=2))
