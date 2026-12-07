"""Read-only replay of saved Arrow data; never imports or opens a hardware transport."""

import gc
import json
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import numpy as np

from lerobot.datasets.sensor_transaction import capture_logical_evidence

REPO = Path(__file__).resolve().parents[5]
RUN = REPO / 'outputs/force_teacher_tuning/66ce5b40aea443b0974d2b4cf9160705/run'
ROOT = RUN / 'rl/evidence'
OUT = Path(__file__).resolve().parent


def measure(name, operation):
    stopped = threading.Event()
    ready = threading.Event()
    stamps = []

    def heartbeat():
        ready.set()
        while not stopped.is_set():
            stamps.append(time.perf_counter_ns())
            time.sleep(0.001)

    thread = threading.Thread(target=heartbeat, name='offline-heartbeat')
    thread.start()
    ready.wait()
    time.sleep(0.03)
    begin = time.perf_counter_ns()
    try:
        result = operation()
    finally:
        end = time.perf_counter_ns()
        time.sleep(0.03)
        stopped.set()
        thread.join()
    overlaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:]) if a <= end and b >= begin]
    return {'operation': name, 'duration_ms': (end - begin) / 1e6,
            'heartbeat_max_gap_ms': max(overlaps, default=0),
            'heartbeat_gaps_over_15ms': sum(gap > 15 for gap in overlaps),
            'heartbeat_largest_gaps_ms': sorted(overlaps, reverse=True)[:5],
            'result': result}


def main():
    assert RUN.is_dir(), RUN
    files = sorted(ROOT.rglob('*'))
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()}
    report = {'hardware_io': False, 'source_read_only': True, 'switch_interval_s': sys.getswitchinterval(),
              'gc_enabled': gc.isenabled(), 'checks': []}
    report['checks'].append(measure('baseline_200ms_wait', lambda: time.sleep(0.2)))
    for role, folder in [('raw', ROOT / 'raw/sensors/gripper_force'), ('sync', ROOT / 'raw/sync')]:
        path = next(folder.glob('*.parquet'))
        with pq.ParquetFile(path) as parquet:
            batch = next(parquet.iter_batches(batch_size=4096))
        for repeat in range(3):
            report['checks'].append(measure(f'{role}_4096_to_pylist_{repeat}', lambda: len(batch.to_pylist())))
    journal = json.loads(next((ROOT / 'meta/sensor_transactions').glob('*.json')).read_text())
    transaction = SimpleNamespace(root=ROOT, journal=journal)
    report['checks'].append(measure('capture_logical_evidence_read_only', lambda: capture_logical_evidence(
        transaction, path_resolver=lambda relative: ROOT / relative)))
    # Recreate only the main, camera-free save using the exact recorded numeric frames.
    # This writes a separate diagnostic Dataset, never the original evidence tree.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import lerobot.datasets.dataset_writer as writer_module

    info = json.loads((ROOT / 'meta/info.json').read_text())
    fields = ('observation.state', 'observation.tactile', 'action')
    features = {key: info['features'][key] for key in fields}
    destination = OUT / ('offline_main_save_' + uuid.uuid4().hex[:8])
    dataset = LeRobotDataset.create(repo_id='local/timeout_diagnostic', root=destination,
                                   fps=50, robot_type='b601_gripper', use_videos=False, features=features)
    main = pq.read_table(next((ROOT / 'data').rglob('*.parquet'))).to_pydict()
    for index in range(len(main['index'])):
        frame = {key: np.asarray(main[key][index], dtype=np.float32).reshape(features[key]['shape'])
                 for key in fields}
        dataset.add_frame({**frame, 'task': 'Contact force tracking for bottle'})
    phases = []

    def wrap(obj, name):
        original = getattr(obj, name)

        def wrapped(*args, **kwargs):
            begin = time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                phases.append({'method': name, 'begin_ns': begin, 'end_ns': time.perf_counter_ns()})

        setattr(obj, name, wrapped)

    for name in ('_save_episode_data', '_wait_image_writer'):
        wrap(dataset.writer, name)
    wrap(dataset.writer._meta, 'save_episode_tasks')
    wrap(writer_module, 'compute_episode_stats')
    report['checks'].append(measure('main_dataset_save_19009_frames', dataset.save_episode))
    report['main_save_phases'] = [{**phase, 'duration_ms': (phase['end_ns'] - phase['begin_ns']) / 1e6}
                                  for phase in phases]
    report['checks'].append(measure('main_dataset_finalize', dataset.finalize))
    report['diagnostic_dataset'] = str(destination)
    after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()}
    report['source_tree_and_mtimes_unchanged'] = before == after
    assert before == after
    (OUT / 'offline_pause_probe.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for result in report['checks']:
        print(json.dumps({k: v for k, v in result.items() if k != 'result'}), flush=True)


if __name__ == '__main__':
    main()
