import json
import time
from pathlib import Path

from motorbridge import Controller
from lerobot.robots.rebot_b601_follower.control_io import B601BusLease

report = {'port': 'COM22', 'motor_id': 7, 'feedback_id': 23,
          'enable_attempted': False, 'position_attempted': False, 'operations': []}
lease = B601BusLease('damiao', 'COM22')
lease.acquire()
bus = motor = None
try:
    bus = Controller.from_dm_serial(serial_port='COM22', baud=921600)
    motor = bus.add_damiao_motor(7, 23, '4310')
    for name in ('disable', 'clear_error', 'disable'):
        started = time.perf_counter_ns()
        getattr(motor, name)()
        report['operations'].append({'name': name, 'started_ns': started,
                                     'returned_ns': time.perf_counter_ns()})
        time.sleep(.02)
finally:
    if motor is not None:
        motor.close()
    if bus is not None:
        bus.close()
    lease.release()
    report['transport_closed'] = True
    report['disabled_feedback_observed'] = False
    report['note'] = 'SDK returns only. Independent fresh query must confirm disabled.'
    Path(__file__).with_name('reconnect_cleanup.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
