"""Single-process CPU inference diagnosis. No hardware modules or transport access."""
import argparse,copy,ctypes,gc,json,multiprocessing as mp,os,platform,sys,threading,time
from pathlib import Path
import numpy as np
import torch
from lerobot.force_rl import model
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.observations import Observation

OUT=Path(__file__).resolve().parent
CHECKPOINT=OUT.parent/'offline_freeze_20261110_01/frozen/balanced/deployment.pt'
K=ctypes.WinDLL('kernel32',use_last_error=True)
K.GetCurrentThread.restype=ctypes.c_void_p
K.QueryThreadCycleTime.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulonglong)]
K.QueryThreadCycleTime.restype=ctypes.c_int
K.GetCurrentProcessorNumber.restype=ctypes.c_ulong
K.SetThreadAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
K.SetThreadAffinityMask.restype=ctypes.c_size_t

def cycles():
    value=ctypes.c_ulonglong()
    if not K.QueryThreadCycleTime(K.GetCurrentThread(),ctypes.byref(value)):raise ctypes.WinError(ctypes.get_last_error())
    return value.value

def summary(a):
    a=np.asarray(a,float)
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),max=float(a.max()),over20=int((a>20).sum()))

def serialization_process(stop,ready,label,controls,raws):
    control=json.loads((OUT/'thread_workload_control_row.json').read_bytes())
    raw=json.loads((OUT/'thread_workload_raw_rows.json').read_bytes());events=[]
    ready.set()
    while not stop.wait(.020):
        t=time.perf_counter_ns()
        for _ in range(controls):json.dumps(control,allow_nan=False)
        for r in raw[:raws]:json.dumps(r,allow_nan=False)
        events.append({'kind':'json_burst','start_ns':t,'end_ns':time.perf_counter_ns(),'thread':threading.get_ident(),'pid':os.getpid()})
    (OUT/f'{label}_worker_events.json').write_text(json.dumps(events),encoding='utf-8')

class OfflineRecorders:
    """Actual recording code with the repository's Fake sensor; no device construction."""
    def __init__(self,args,events):
        from lerobot.force_control.fake_hardware import FakeForceSensor,FakePlant
        from lerobot.force_control.owner import OwnerSnapshot,OwnerSubscription
        from lerobot.force_control.trace import BenchTrace
        from lerobot.force_rl.sidecar import RLSidecarRecorder
        from lerobot.datasets.sensor_spool import SensorParquetSpoolWriter
        self.OwnerSnapshot=OwnerSnapshot;self.OwnerSubscription=OwnerSubscription;self.subs=[]
        self.sensor=FakeForceSensor(FakePlant(position_deg=6),sample_rate_hz=400)
        self.sensor.connect();self.events=events;self.first_flush=threading.Event()
        self.spool_class=SensorParquetSpoolWriter;self.original_flush=SensorParquetSpoolWriter.flush
        original=self.original_flush
        def flush(spool):
            t=time.perf_counter_ns();rows=len(spool._rows)
            result=original(spool)
            events.append({'kind':'raw_flush','start_ns':t,'end_ns':time.perf_counter_ns(),'rows':rows,'thread':threading.get_ident()})
            if rows:self.first_flush.set()
            return result
        SensorParquetSpoolWriter.flush=flush
        self.template=json.loads((OUT/'thread_workload_control_row.json').read_bytes())
        self.root=OUT/(args.label+'_SYNTHETIC_recording')
        self.sidecar=RLSidecarRecorder(self.root/'evidence',self.sensor,self,force_instance='gripper_force')
        self.trace=None
        self.sidecar.start(timeout_s=30)
        if not self.first_flush.wait(15):raise TimeoutError('Synthetic Raw preflight flush not ready')
        if args.recorders=='both':
            self.trace=BenchTrace(self.root/'trace',self.sensor,{'source':'offline_synthetic_diagnostic_not_formal_experiment'},raw_capacity=4096)
            self.trace.start()
    def subscribe(self,capacity):
        sub=self.OwnerSubscription(capacity);self.subs.append(sub);return sub
    def unsubscribe(self,sub):sub.closed=True
    def publish(self,tick):
        t=time.perf_counter_ns();sample=self.sensor.read_latest_before(t)
        row=copy.deepcopy(self.template)
        row.update(tick_id=tick,tick_start_ns=t-1000,decision_anchor_ns=t,force_timestamp_ns=sample.timestamp_ns,
            force_arrival_timestamp_ns=sample.arrival_timestamp_ns,force_sequence=sample.sequence,force_hardware_sequence=sample.hardware_sequence,
            force_status=sample.status,force_valid=True,force_left_N=sample.values['left.normal_force'],force_right_N=sample.values['right.normal_force'],
            failure_reason=None,phase='FORCE_TRACK',send_status='submitted')
        row['rl']['requested_stage']='evaluate_sac'
        for sub in self.subs:
            if not sub.closed:sub.queue.put_nowait(self.OwnerSnapshot(row,None,(),0,'TEACHER',tick))
        if self.trace:
            assert self.trace.submit(row)
            self.trace.check_health()
        self.sidecar.check_health()
    def close(self):
        try:
            if self.trace:self.trace.close('OFFLINE_DIAGNOSTIC',True)
            self.sidecar.close(timeout_s=60)
            self.status=self.sidecar.status
        finally:
            self.spool_class.flush=self.original_flush
            self.sensor.disconnect()

def main(args):
    assert (OUT.parent/'matched_repeat_20261110_01/STOP').exists()
    torch.set_num_threads(1)
    previous_affinity=None
    if args.core is not None:
        previous_affinity=K.SetThreadAffinityMask(K.GetCurrentThread(),1<<args.core)
        if not previous_affinity:raise ctypes.WinError(ctypes.get_last_error())
    policy=load_policy(CHECKPOINT,device='cpu');actor,norm,scale,_=policy;actor.eval()
    assert actor.config.actor_target_age is False and actor.config.actor_control_dt is False
    with np.load(OUT/'R09_inputs.npz') as archive:data={k:archive[k] for k in archive.files}
    offsets=data['offsets']
    obs=[Observation(data['history'][offsets[i]:offsets[i+1]],data['state'][i]) for i in range(len(offsets)-1)]
    if args.switch_ms is not None:sys.setswitchinterval(args.switch_ms/1000)
    if args.gc_off:gc.disable()
    events=[];active_gc={};phases={};current={};records=[]
    def gc_trace(phase,info):
        key=(threading.get_ident(),info['generation'])
        if phase=='start':active_gc[key]=time.perf_counter_ns()
        elif key in active_gc:events.append({'kind':'gc','start_ns':active_gc.pop(key),'end_ns':time.perf_counter_ns(),'thread':key[0],'generation':key[1]})
    gc.callbacks.append(gc_trace)
    original_collate=model.collate;original_gru=actor.encoder.history.forward
    def measure(name,fn,*a,**kw):
        c=cycles();t=time.perf_counter_ns();result=fn(*a,**kw)
        wall=time.perf_counter_ns()-t;cpu=cycles()-c
        current[name+'_ms']=wall/1e6;current[name+'_cycles']=cpu
        return result
    if args.phases:
        model.collate=lambda *a,**kw:measure('collate',original_collate,*a,**kw)
        actor.encoder.history.forward=lambda *a,**kw:measure('gru',original_gru,*a,**kw)
    for i in range(100):model.predict_speed(actor,obs[i%len(obs)],norm,scale)
    gc.collect();events.clear()
    stop=threading.Event();worker=None;recorders=None;separate_process=None
    if args.recorders!='none':
        assert args.paced,'Recording load comparison requires 50 Hz pacing'
        recorders=OfflineRecorders(args,events)
        gc.collect();events.clear()
    if args.json_thread:
        control=json.loads((OUT/'thread_workload_control_row.json').read_bytes())
        raw=json.loads((OUT/'thread_workload_raw_rows.json').read_bytes())
        def background():
            # Deliberate GIL-contention positive control, not a reconstruction of the historical writer schedule.
            while not stop.wait(.020):
                t=time.perf_counter_ns()
                for _ in range(args.json_controls):json.dumps(control,allow_nan=False)
                for r in raw[:args.json_raws]:json.dumps(r,allow_nan=False)
                events.append({'kind':'json_burst','start_ns':t,'end_ns':time.perf_counter_ns(),'thread':threading.get_ident()})
        worker=threading.Thread(target=background);worker.start()
    if args.json_process:
        assert not args.json_thread
        context=mp.get_context('spawn');stop=context.Event();ready=context.Event()
        separate_process=context.Process(target=serialization_process,args=(stop,ready,args.label,args.json_controls,args.json_raws))
        separate_process.start()
        if not ready.wait(30):raise TimeoutError('Offline serializer process did not initialize')
    start=time.perf_counter();deadline=start;next_report=start+20
    max_error=0.
    try:
        for i in range(args.count):
            if args.paced:
                delay=deadline-time.perf_counter()
                if delay>0:time.sleep(delay)
                deadline+=.02
            j=(len(obs)-1) if args.fault_only else i%len(obs)
            current.clear();c0=cycles();cpu0=time.thread_time_ns();core0=K.GetCurrentProcessorNumber();t0=time.perf_counter_ns()
            y=model.predict_speed(actor,obs[j],norm,scale)
            t1=time.perf_counter_ns();c1=cycles();cpu1=time.thread_time_ns();core1=K.GetCurrentProcessorNumber()
            err=abs(y-float(data['speeds'][j]));max_error=max(max_error,err)
            records.append(dict(i=i,input_tick=int(data['tick_ids'][j]),start_ns=t0,end_ns=t1,wall_ms=(t1-t0)/1e6,
                thread_cycles=c1-c0,thread_cpu_ms=(cpu1-cpu0)/1e6,core_start=core0,core_end=core1,speed=y,error=err,**current))
            if recorders:recorders.publish(i)
            if time.perf_counter()>=next_report:
                print(json.dumps({'label':args.label,'calls':i+1,'max_ms':max(r['wall_ms'] for r in records)}),flush=True);next_report+=20
    finally:
        stop.set()
        if worker:worker.join(5)
        if separate_process:
            separate_process.join(10)
            assert separate_process.exitcode==0,separate_process.exitcode
            events.extend(json.loads((OUT/f'{args.label}_worker_events.json').read_bytes()))
        if recorders:recorders.close()
        model.collate=original_collate;actor.encoder.history.forward=original_gru
        gc.callbacks.remove(gc_trace)
        if previous_affinity:K.SetThreadAffinityMask(K.GetCurrentThread(),previous_affinity)
    assert max_error<.002,max_error
    for r in records:
        overlap=[e for e in events if e['start_ns']<r['end_ns'] and e['end_ns']>r['start_ns']]
        r['gc_overlap']=any(e['kind']=='gc' for e in overlap)
        r['json_overlap']=any(e['kind']=='json_burst' for e in overlap)
        r['raw_flush_overlap']=any(e['kind']=='raw_flush' for e in overlap)
    summary_data={k:summary([r[k] for r in records]) for k in ('wall_ms','thread_cycles','thread_cpu_ms',*(['collate_ms','gru_ms'] if args.phases else []))}
    result=dict(label=args.label,args=vars(args),environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),switch_interval=sys.getswitchinterval(),pid=os.getpid(),owner_native_thread_id=threading.get_native_id(),gc_enabled=gc.isenabled()),
        elapsed_s=time.perf_counter()-start,summary=summary_data,maximum_prediction_error_deg_s=max_error,
        synthetic_recording_status=recorders.status if recorders else None,
        gc_events=len([e for e in events if e['kind']=='gc']),top=sorted(records,key=lambda r:r['wall_ms'],reverse=True)[:20],
        limits='Thread cycles are not converted into elapsed time. Simulated JSON bursts are a positive control, not evidence of the R09 writer schedule. Offline replay excludes live serial, X518 and actual recorder unless separately documented.')
    (OUT/f'{args.label}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (OUT/f'{args.label}_calls.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    (OUT/f'{args.label}_events.json').write_text(json.dumps(events,indent=2),encoding='utf-8')
    print(json.dumps({'label':args.label,'elapsed_s':result['elapsed_s'],'summary':summary_data,'max_error':max_error,'gc_events':result['gc_events']},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--label',required=True);p.add_argument('--count',type=int,default=3000)
    for flag in ('phases','paced','fault-only','gc-off','json-thread','json-process'):p.add_argument('--'+flag,action='store_true')
    p.add_argument('--switch-ms',type=float);p.add_argument('--recorders',choices=['none','sidecar','both'],default='none')
    p.add_argument('--core',type=int);p.add_argument('--json-controls',type=int,default=16);p.add_argument('--json-raws',type=int,default=128)
    main(p.parse_args())
