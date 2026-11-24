"""Isolated SwanLab process; networking is disabled before importing the SDK."""
import contextlib
from datetime import datetime
import io
import json
import os
import socket
import sys


def blocked(*args, **kwargs):
    raise OSError('network disabled for offline tracker')


socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.create_connection = blocked
request = json.load(sys.stdin)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import swanlab
    if swanlab.__version__ != '0.7.20':
        raise RuntimeError('unexpected SwanLab version')
    swanlab.init(project='inner-loop-offline', experiment_name=request['key'] + '-g' + str(request['generation']),
                 group=request['group'], job_type=request['job_type'], mode='offline',
                 logdir=request['logdir'], config={'projection': 'sqlite_snapshot', 'generation': request['generation'],
                 'epoch_history_timing': 'imported_after_finish', 'synthetic_fixture': request['synthetic_fixture']})
    for index, event in enumerate(request['series']):
        kind = event['kind']
        values = {'events/' + (kind if kind in ('start', 'heartbeat', 'end', 'failure', 'keep', 'evaluation', 'epoch_history', 'epoch') else 'other'): 1}
        timestamp = event.get('timestamp')
        if isinstance(timestamp, str):
            try:
                dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                if dt.tzinfo is not None:
                    values['events/occurred_at_unix'] = dt.timestamp()
            except ValueError:
                pass
        for name, value in event.get('metrics', {}).items():
            values['imported_epoch/' + name] = value
        # Training points use the trainer's cumulative step; lifecycle events
        # precede imported history and retain their own event indices.
        training_step = event.get('metrics', {}).get('step')
        log_step = int(training_step) if kind in ('epoch_history', 'epoch') and isinstance(training_step, int) and not isinstance(training_step, bool) else index
        swanlab.log(values, step=log_step)
    swanlab.finish()
print(json.dumps({'status': 'ok'}))
