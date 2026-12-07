"""Update experiment bookkeeping from saved evidence; never opens devices."""
import argparse,json
from pathlib import Path

OUT=Path(__file__).resolve().parent


def main(args):
    registry=json.loads((OUT/'formal_registry.json').read_bytes())
    for slot in registry['slots']:
        matches=list(OUT.glob(slot['run_id']+'_*'))
        if not matches:continue
        [folder]=matches
        slot['log_path']=str(folder)
        plan=json.loads((folder/'plan.json').read_bytes())
        slot['reset_id']=plan['reset_confirmation']
        slot['checkpoint_sha256']=plan['balanced_sha256'] if plan['controller']=='balanced' else None
        slot['ip_final_config_sha256']=plan['ip_final_config_sha256']
        events=folder/'events.jsonl'
        if events.exists():
            for line in events.read_text().splitlines():
                e=json.loads(line)
                if e['event']=='evaluation_started':slot['actual_start']=e['local_time']
        terminal=folder/'terminal.json'
        if terminal.exists():
            end=json.loads(terminal.read_bytes());slot['stop_reason']=end.get('runner_error')
            slot['disabled_feedback_observed']=end.get('disabled_feedback_observed',end.get('exit_confirmed'))
            slot['status']='stopped' if end.get('runner_error') or end.get('errors') else 'complete'
            path=folder/'metrics.json'
            if path.exists():
                metrics=json.loads(path.read_bytes());slot['initial_gate']=all(g['pass_gate'] for g in metrics['pre_step_gates']) if metrics['pre_step_gates'] else None
                slot['results']={'hold5':metrics['hold5'],'steps':[{k:s[k] for k in ('target_N','repeat','raw_final_entry_s','raw_min_N','raw_mae_N','raw_iae_Ns','tail5_mae_N','first_entry_then_exit_count')} for s in metrics['down_steps']],
                                 'deadline_misses':metrics['total_deadline_misses'],'errors':metrics['errors']}
        else:slot['status']='running' if args.active and folder.name==args.active else 'started'
    complete=sum(all(s['status']=='complete' for s in registry['slots'] if s['pair']==pair) for pair in range(1,7))
    registry['completed_pairs']=complete
    registry['fully_gate_matched_pairs']=sum(all(s['status']=='complete' and s.get('initial_gate') is True for s in registry['slots'] if s['pair']==pair) for pair in range(1,7))
    stopped=(OUT/'STOP').exists()
    if stopped:
        for slot in registry['slots']:
            if slot['status'] not in ('complete','stopped'):
                slot['status']='not_run_due_to_protection'
        registry['stop_event']='R09 decision_expired; STOP latch retained; no automatic reset or restart'
    registry['status']='stopped_on_protection' if stopped else ('complete' if complete==6 else ('formal_running' if args.active else 'awaiting_next_reset'))
    (OUT/'formal_registry.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
    status={'status':registry['status'],'active_run':None if stopped else args.active,'active_exec_session_id':None if stopped else args.session_id,
            'formal_pairs_completed':complete,'fully_gate_matched_pairs':registry['fully_gate_matched_pairs'],'completed_formal_runs':[s['run_id'] for s in registry['slots'] if s['status']=='complete'],
            'ip_final_config_sha256':registry['ip_final_config_sha256'],'pending_input':None if stopped or args.active else args.pending,
            'stop_latch':str(OUT/'STOP') if stopped else None,
            'unstarted_formal_runs':[s['run_id'] for s in registry['slots'] if s['status']=='not_run_due_to_protection']}
    (OUT/'execution_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps(status))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--active');p.add_argument('--session-id',type=int);p.add_argument('--pending');main(p.parse_args())
