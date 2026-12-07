"""Inspect acquisition versus parent publication around the saved fault."""
import json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
row=json.loads((OUT/'fault_row.json').read_bytes());anchor=row['decision_anchor_ns']
base=OUT.parent/'matched_repeat_20261110_01/R09_balanced'
terminal=json.loads((base/'terminal.json').read_bytes())
run=Path(terminal['result']).parent
records=[]
with (run/'stream/raw_force.jsonl').open() as f:
    for line in f:
        r=json.loads(line)
        if anchor-100_000_000<=r['timestamp_ns']<=anchor+100_000_000:
            records.append(dict(sequence=r['sequence'],measurement_ms=(r['timestamp_ns']-anchor)/1e6,
                arrival_ms=(r['arrival_timestamp_ns']-anchor)/1e6,delivery_age_ms=(r['arrival_timestamp_ns']-r['timestamp_ns'])/1e6))
arrival=np.array([r['arrival_ms'] for r in records]);stamp=np.array([r['measurement_ms'] for r in records])
within=[r for r in records if 0<=r['arrival_ms']<=28]
result={'anchor_ns':anchor,'tick_start_ns':row['tick_start_ns'],'candidate_safety_rejection':row.get('rl_safety_rejection'),
    'raw_arrivals_between_anchor_and_plus28ms':len(within),'raw_max_arrival_gap_in_200ms':float(np.diff(arrival).max()),
    'raw_max_measurement_gap_in_200ms':float(np.diff(stamp).max()),'max_delivery_age_ms':max(r['delivery_age_ms'] for r in records),
    'rows':records,'limits':'Inference start/end were not logged, so anchor..anchor+28ms is an approximate early decision interval, not exact inference alignment.'}
(OUT/'arrival_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));print(json.dumps(within))
