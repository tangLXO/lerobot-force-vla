"""Independently verify actual targets, artifact hashes and the unchanged baseline."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


report=json.loads((ROOT/'report.json').read_text())
assert report['complete'] and len(report['results'])==36
manifest=json.loads((PROJECT/'outputs/teleop_contract_20261115/prepared_final/manifest.json').read_text())
logs={}
for e in manifest['episodes']:
    if e['episode_uid'] not in logs:logs[e['episode_uid']]=[json.loads(s) for s in Path(e['source']).read_text().splitlines()]
baseline_exact=0
for r in report['results']:
    ck=ROOT/r['checkpoint'];p=ROOT/(ck.stem+'_predictions.npz')
    assert sha(ck)==r['sha256'] and sha(p)==r['prediction_sha256']
    with np.load(p,allow_pickle=False) as z:data=dict(z)
    errs=[]
    for pred,uid,i,delta in zip(data['prediction'],data['episode_uid'],data['row_index'],data['delta_deg'],strict=True):
        assert uid in r['held'] and uid not in r['training_episodes']
        row=logs[str(uid)][int(i)];candidate=row['q_measured_deg']+row['close_sign']*pred
        assert abs(row['close_sign']*(candidate-row['q_prev_sent_deg'])-delta)<1e-10
        errs.append(abs(candidate-row['q_sent_deg']))
    np.testing.assert_allclose(errs,data['error_deg'],atol=1e-10,rtol=0)
    assert abs(np.mean(errs)-r['metrics']['all']['mae_deg'])<1e-10
    if r['arm']=='A':
        old=PROJECT/'outputs/teleop_arch_history_20261116'/f"{r['split']}_gru128x2_h5_measured_offset_seed{r['seed']}_predictions.npz"
        with np.load(old,allow_pickle=False) as z:
            np.testing.assert_array_equal(data['prediction'],z['prediction'])
            np.testing.assert_array_equal(data['row_index'],z['row_index'])
            np.testing.assert_array_equal(data['episode_uid'],z['episode_uid'])
        baseline_exact+=1
for path,v in report['evidence'].items():
    p=Path(path);assert sha(p)==v['sha256'] and p.stat().st_mtime_ns==v['mtime_ns']
out={'complete':True,'models_and_predictions_verified':36,'independent_target_errors_verified':36,
     'baseline_exact_matches_prior_sweep':baseline_exact,'sources_unchanged':True,
     'max_cpu_gpu_target_difference_deg':max(r['cpu_gpu_max_target_diff_deg'] for r in report['results'])}
(ROOT/'final_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(out)
