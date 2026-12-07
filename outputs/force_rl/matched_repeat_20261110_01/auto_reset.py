"""Operator-authorized fixed-angle opening between completed formal runs."""
from __future__ import annotations

import argparse,json,time
from pathlib import Path

import run_single as common
from b601_session import SessionController
from b601_supervised_bench import run as review_existing
from session_helpers import wait_snapshot

OUT=Path(__file__).resolve().parent
ANGLE=-255.0


def main(args):
    if (OUT/'STOP').exists():raise RuntimeError('Experiment STOP latch is set; no device access')
    folder=OUT/f"reset_before_{args.before}"
    folder.mkdir(exist_ok=False)
    common.LOG=folder/'events.jsonl'
    op=json.loads((OUT/'final_ip_operator_settings.json').read_bytes())
    speed=float(op['values']['position_speed_deg_s'])
    assert speed==150 and -270<ANGLE<0
    operator=folder/'operator_settings.json';operator.write_text(json.dumps(op,indent=2),encoding='utf-8')
    plan={'mode':'automatic_fixed_angle_opening','target_deg':ANGLE,'position_speed_deg_s':speed,
          'position_tolerance_deg':.1,'contact_clear_per_channel_abs_N':.1,'stable_observation_s':1,
          'before_run':args.before,'authorization':'User instructed automatic opening to one fixed angle for all remaining experiments; on-site supervision and independent protection were already confirmed.',
          'safety_changes':None,'object_reseated':False}
    (folder/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    def review(output,*,reviewed_config):
        cfg=json.loads(Path(reviewed_config).read_bytes())['config']
        common.check_config(cfg,2.5,12.)
        assert cfg['initial_mode']=='position' and cfg['initial_position_deg']==ANGLE and cfg['initial_position_speed_deg_s']==speed
        return review_existing(output,reviewed_config=reviewed_config)
    session=SessionController(settings_path=operator,calibration_path=op['calibration_file'],output_root=folder,
                              gripper_only=True,services={'review':review})
    session.set_preview_enabled(False);session.start()
    failure=None
    try:
        wait_snapshot(session,lambda s:s.state=='disconnected',10)
        request=session.request('connect')
        snap=wait_snapshot(session,lambda s:s.state=='monitoring' and s.telemetry.get('joint_valid') and s.telemetry.get('force_valid'),20,request=request)
        r=snap.telemetry
        assert r['joint_status_code']==0 and snap.exit_confirmed
        assert r['q_measured_deg']>=ANGLE-.1,'Fixed reset would require closing from a more-open position'
        common.emit('reset_fresh_disabled',q_deg=r['q_measured_deg'],force_N=r['force_mean_N'],target_deg=ANGLE,speed_deg_s=speed)
        request=session.request('start',{'mode':'position','confirmed':True,'position_deg':ANGLE,'position_speed_deg_s':speed})
        snap=wait_snapshot(session,lambda s:s.state=='running' or bool(s.log_path),30,request=request)
        if snap.state!='running':raise RuntimeError(snap.error or snap.message)
        deadline=time.monotonic()+10;since=None;last=None;proof=[]
        while time.monotonic()<deadline:
            r=common.active(session);stamp=r.get('decision_anchor_ns')
            if stamp!=last:
                clear=(r['force_valid'] and r['feedback_valid'] and abs(r['q_measured_deg']-ANGLE)<=.1
                       and abs(r['force_left_N'])<.1 and abs(r['force_right_N'])<.1)
                if clear:
                    if since is None:since=stamp;proof=[]
                    proof.append({k:r.get(k) for k in ('decision_anchor_ns','q_measured_deg','force_left_N','force_right_N','force_age_ns','feedback_age_ns')})
                    if stamp-since>=1e9:
                        common.emit('fixed_angle_and_contact_clear_verified',q_deg=r['q_measured_deg'],force_left_N=r['force_left_N'],force_right_N=r['force_right_N'],stable_s=(stamp-since)/1e9)
                        (folder/'contact_clear_proof.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
                        break
                else:since=None;proof=[]
                last=stamp
            time.sleep(.025)
        else:raise TimeoutError('Fixed-angle contact-clear criterion not reached; no further opening attempted')
    except BaseException as exc:
        failure=exc;common.emit('reset_problem',error=repr(exc))
    finally:
        session.stop()
        end=time.monotonic()+90
        while time.monotonic()<end:
            snap=session.snapshot()
            if snap.state in ('disconnected','recovery_required'):
                if snap.log_path:
                    result=json.loads(Path(snap.log_path).read_bytes())
                    shutdown=result.get('shutdown_evidence',{})
                    disabled=shutdown.get('fault_disposition',{}).get('disabled_feedback_observed',False)
                    closed=shutdown.get('transport_closed',False)
                else:result={};disabled=snap.exit_confirmed;closed=snap.exit_confirmed
                terminal={'state':snap.state,'result':str(snap.log_path) if snap.log_path else None,
                    'exit_confirmed':snap.exit_confirmed,'disabled_feedback_observed':disabled,'transport_closed':closed,
                    'errors':result.get('errors',[]),'runner_error':repr(failure) if failure else None}
                (folder/'terminal.json').write_text(json.dumps(terminal,indent=2),encoding='utf-8')
                common.emit('reset_terminal',**terminal)
                if not disabled or not closed or result.get('errors'):
                    failure=failure or RuntimeError('Reset shutdown not confirmed clean')
                break
            time.sleep(.05)
        else:failure=failure or TimeoutError('Reset stop did not complete')
        session.close()
        while not session.closed:time.sleep(.05)
    if failure:raise failure


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--before',required=True);main(p.parse_args())
