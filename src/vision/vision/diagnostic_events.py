'Opt-in, bounded metadata diagnostics. No ROS or image dependencies.'
import atexit
from collections import deque
import itertools
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

CAPACITY = 4096
EVENT_BYTES = 4096
FILE_BYTES = 64 * 1024 * 1024
STATUS_RESERVE = 8192
WRITE_BATCH_EVENTS = 1024
PRODUCERS = ('obj_detect', 'det_tf', 'patrol', 'collector')
IDENTITIES = ('source_stamp', 'sim_ns', 'target', 'attempt', 'view', 'request', 'generation')

def _value(value, depth=0):
    """Bound metadata work before serialization; reject opaque/image objects."""
    if depth > 4:
        raise ValueError('metadata_depth_limit')
    if value is None or type(value) in (bool, int):
        if type(value) is int and value.bit_length() > 128:
            raise ValueError('integer_too_large')
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('nonfinite_metadata')
        return value
    if type(value) is str:
        if len(value) > 512:
            raise ValueError('string_too_large')
        return value
    if type(value) in (tuple, list):
        if len(value) > 64:
            raise ValueError('sequence_too_large')
        return [_value(v, depth + 1) for v in value]
    if type(value) is dict:
        if len(value) > 40:
            raise ValueError('mapping_too_large')
        result = {}
        for k, v in value.items():
            if type(k) is not str or len(k) > 64 or k.lower() in (
                    'image', 'pixels', 'rgb_bytes', 'depth_bytes', 'raw', 'data', 'base64'):
                raise ValueError('invalid_metadata_key')
            result[k] = _value(v, depth + 1)
        return result
    raise ValueError('unsupported_metadata_type')

def _null_paths(value, prefix='fields'):
    if value is None:
        return {prefix: 'not_recorded_by_existing_stage'}
    if type(value) is dict:
        return {k: reason for key,v in value.items()
                for k,reason in _null_paths(v, prefix+'.'+key).items()}
    if type(value) is list:
        return {k: reason for index,v in enumerate(value)
                for k,reason in _null_paths(v, prefix+'.'+str(index)).items()}
    return {}

def _metadata(fields):
    'Copy/validate metadata and collect null reasons in ONE iterative walk.'
    if type(fields) is not dict or len(fields) > 40:
        raise ValueError('invalid_fields')
    result, missing = {}, {}
    frames = [(iter(fields.items()), result, 0, 'fields', True, True)]
    while frames:
        iterator, output, depth, prefix, track, mapping = frames[-1]
        try:
            key, value = next(iterator)
        except StopIteration:
            frames.pop()
            continue
        if mapping and (type(key) is not str or len(key) > 64 or key.lower() in (
                'image', 'pixels', 'rgb_bytes', 'depth_bytes', 'raw', 'data', 'base64')):
            raise ValueError('invalid_metadata_key')
        child_depth = depth + 1
        if child_depth > 4:
            raise ValueError('metadata_depth_limit')
        child_track = track and not (depth == 0 and key in IDENTITIES)
        kind = type(value)
        if value is None:
            if child_track:
                missing[prefix + '.' + str(key)] = 'not_recorded_by_existing_stage'
            output[key] = None
        elif kind is bool:
            output[key] = value
        elif kind is int:
            if value.bit_length() > 128:
                raise ValueError('integer_too_large')
            output[key] = value
        elif kind is float:
            if not math.isfinite(value):
                raise ValueError('nonfinite_metadata')
            output[key] = value
        elif kind is str:
            if len(value) > 512:
                raise ValueError('string_too_large')
            output[key] = value
        elif kind is dict:
            if len(value) > 40:
                raise ValueError('mapping_too_large')
            child = {}
            output[key] = child
            frames.append((iter(value.items()), child, child_depth,
                prefix + '.' + str(key) if child_track else None, child_track, True))
        elif kind is list or kind is tuple:
            if len(value) > 64:
                raise ValueError('sequence_too_large')
            child = [None] * len(value)
            output[key] = child
            frames.append((iter(enumerate(value)), child, child_depth,
                prefix + '.' + str(key) if child_track else None, child_track, False))
        else:
            raise ValueError('unsupported_metadata_type')
    return result, missing

class DiagnosticEvents:
    def __init__(self, root, run_id, producer, *, capacity=CAPACITY,
                 file_bytes=FILE_BYTES, start_writer=True):
        if producer not in PRODUCERS or not run_id or len(run_id) > 128:
            raise ValueError('invalid diagnostic identity')
        if not 1 <= capacity <= CAPACITY or not STATUS_RESERVE < file_bytes <= FILE_BYTES:
            raise ValueError('limits may only be reduced in offline fixtures')
        self.root = Path(root) / producer
        self.root.mkdir(exist_ok=False)
        self.run_id, self.producer, self.pid = run_id, producer, os.getpid()
        self.capacity, self.file_bytes = capacity, file_bytes
        self.queue = deque()
        self.lock = threading.Lock()
        self.wake, self.closing = threading.Event(), threading.Event()
        self.attempts = itertools.count()
        self.losses = {k: itertools.count() for k in (
            'contention', 'full', 'invalid', 'oversize', 'closed', 'file_limit', 'writer_failed')}
        self.accepted = self.written = self.high_water = self.event_bytes = 0
        self.failed = None
        self.finished = False
        self.writer_cpu_ns = self.writer_wall_ns = self.writer_flush_ns = 0
        self.start_ns = time.monotonic_ns()

        self._record_template = dict(schema='d1-event-v1', run_id=run_id,
            producer=producer, pid=self.pid, producer_start_monotonic_ns=self.start_ns,
            seq=None, stage=None, receive_monotonic_ns=None,
            time_units='ns; source/sim=ROS, receive=host monotonic',
            **dict.fromkeys(IDENTITIES))
        self._identity_missing = dict.fromkeys(IDENTITIES, 'not_available_at_this_stage')
        self._encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False,
                                         separators=(',', ':'))
        self.thread = None
        self.close_recorded = False
        self._file = (self.root / 'events.jsonl').open('xb', buffering=65536)
        initial = dict(schema='d1-status-v1', run_id=run_id, producer=producer,
                       pid=self.pid, state='open', complete=False,
                       capacity=capacity, event_bytes_limit=EVENT_BYTES,
                       diagnostic_bytes_limit=file_bytes, metadata_only=True)
        (self.root / 'initial.json').write_text(json.dumps(initial), encoding='utf8')
        if start_writer:
            self.thread = threading.Thread(target=self._writer, name='d1-'+producer, daemon=True)
            self.thread.start()

    @staticmethod
    def _count(counter):

        return counter.__reduce__()[1][0]

    def emit(self, stage, fields):
        seq = next(self.attempts)
        if self.closing.is_set():
            next(self.losses['closed']); return False
        if self.failed is not None:
            next(self.losses['writer_failed']); return False
        if not self.lock.acquire(False):
            next(self.losses['contention']); return False
        try:
            if self.closing.is_set():
                next(self.losses['closed']); return False
            if self.failed is not None:
                next(self.losses['writer_failed']); return False
            if self.accepted - self.written - self._count(self.losses['file_limit']) >= self.capacity:
                next(self.losses['full']); return False
            try:
                values, missing = _metadata(fields() if callable(fields) else fields)
                if type(stage) is not str or len(stage) > 80:
                    raise ValueError('invalid_fields')
                record = self._record_template.copy()
                record['seq'] = seq
                record['stage'] = stage
                record['receive_monotonic_ns'] = time.monotonic_ns()
                identities_missing = self._identity_missing.copy()
                for key in IDENTITIES:
                    value = values.pop(key, None)
                    if value is not None:
                        record[key] = value
                        del identities_missing[key]
                identities_missing.update(missing)
                record['missing_reasons'] = identities_missing
                record['fields'] = values
                encoded = (self._encoder.encode(record) + '\n').encode('utf8')
                if len(encoded) > EVENT_BYTES:
                    next(self.losses['oversize']); return False
            except Exception:
                next(self.losses['invalid']); return False
            self.queue.append(encoded)
            self.accepted += 1
            self.high_water = max(self.high_water,
                self.accepted - self.written - self._count(self.losses['file_limit']))

            return True
        finally:
            self.lock.release()

    def _write_line(self, line):

        if self._file.write(line) != len(line):
            raise OSError('partial_diagnostic_write')

    def _writer(self):
        started = time.monotonic_ns(); cpu = time.thread_time_ns()
        try:
            while True:
                try:
                    line = self.queue.popleft()
                except IndexError:
                    line = None
                if line is None:
                    if self.closing.is_set():
                        break
                    self.wake.wait(.01); self.wake.clear(); continue

                batch = []
                batch_bytes = 0
                for batch_index in range(WRITE_BATCH_EVENTS):
                    if self.event_bytes + batch_bytes + len(line) > self.file_bytes - STATUS_RESERVE:
                        next(self.losses['file_limit'])
                    else:
                        batch.append(line)
                        batch_bytes += len(line)
                    if batch_index + 1 == WRITE_BATCH_EVENTS:
                        break
                    try:
                        line = self.queue.popleft()
                    except IndexError:
                        break
                if batch:
                    self._write_line(b''.join(batch))
                    self.event_bytes += batch_bytes
                    self.written += len(batch)
        except BaseException as exc:
            self.failed = type(exc).__name__ + ':' + str(exc)[:256]
        finally:
            flush_started = time.monotonic_ns()
            try:
                self._file.close()
            except BaseException as exc:
                self.failed = 'flush_failed:' + type(exc).__name__
            finally:
                self.writer_flush_ns = time.monotonic_ns() - flush_started
            self.writer_cpu_ns = time.thread_time_ns() - cpu
            self.writer_wall_ns = time.monotonic_ns() - started
            self.finished = True
            try:
                terminal = self.snapshot()
                data = json.dumps(terminal, ensure_ascii=False, allow_nan=False).encode('utf8')
                if len(data) > STATUS_RESERVE // 2:
                    raise ValueError('status_reserve_exceeded')
                with (self.root / 'final.json').open('xb') as f:
                    f.write(data)
            except BaseException as exc:
                self.failed = 'terminal_write_failed:' + type(exc).__name__

    def snapshot(self):
        losses = {k: self._count(v) for k,v in self.losses.items()}
        return dict(schema='d1-status-v1', run_id=self.run_id, producer=self.producer,
            pid=self.pid, attempted=self._count(self.attempts), accepted=self.accepted,
            written=self.written, queued=len(self.queue), losses=losses,
            accepted_unwritten=self.accepted-self.written-losses['file_limit'],
            high_water=self.high_water, event_bytes=self.event_bytes,
            writer_cpu_ns=self.writer_cpu_ns, writer_wall_ns=self.writer_wall_ns,
            writer_flush_ns=self.writer_flush_ns,
            writer_finished=self.finished, error=self.failed,
            complete=bool(self.finished and self.closing.is_set() and not self.failed
                and not any(losses.values()) and self.accepted == self.written),
            metadata_only=True)

    def close(self, timeout=.5):
        with self.lock:
            self.closing.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(timeout)
        state = self.snapshot()
        if not self.close_recorded:
            self.close_recorded = True
            try:
                data = json.dumps(state, ensure_ascii=False, allow_nan=False).encode('utf8')
                if len(data) > STATUS_RESERVE // 2:
                    raise ValueError('close_status_reserve_exceeded')
                with (self.root / 'closed.json').open('xb') as f:
                    f.write(data)
            except Exception as exc:
                self.failed = 'close_record_failed:' + type(exc).__name__
                state = self.snapshot()
        return state

def diagnostic_from_environment(producer):
    if os.environ.get('VISUAL_SERVOING_D1_DIAGNOSTICS') != '1':
        return None
    try:
        root = Path(os.environ['VISUAL_SERVOING_D1_OUTPUT'])
        run_id = os.environ['VISUAL_SERVOING_D1_RUN_ID']
        if not root.is_absolute() or not root.is_dir():
            raise ValueError('explicit existing absolute diagnostic root required')
        recorder = DiagnosticEvents(root, run_id, producer)
        atexit.register(recorder.close)
        return recorder
    except Exception as exc:

        print('D1_INIT_FAILED '+producer+':'+type(exc).__name__, file=sys.stderr)
        return None

def read_complete(root):
    """Conservative reader; malformed, mixed, partial or lossy logs are incomplete."""
    try:
        root = Path(root)
        initial = json.loads((root/'initial.json').read_text())
        final = json.loads((root/'final.json').read_text())
        closed = json.loads((root/'closed.json').read_text())
        payload = (root/'events.jsonl').read_bytes()
        lines = payload.splitlines(keepends=True)
        if any(not line.endswith(b'\n') or len(line) > EVENT_BYTES for line in lines):
            return False
        rows = [json.loads(line) for line in lines]
        if sum(p.stat().st_size for p in root.iterdir() if p.is_file()) > initial['diagnostic_bytes_limit']:
            return False
        if not final['complete'] or not closed['complete']:
            return False
        for status in (final, closed):
            if (status['attempted'] != len(rows) or status['accepted'] != len(rows)
                    or status['written'] != len(rows) or status['queued'] != 0
                    or status['accepted_unwritten'] != 0 or any(status['losses'].values())
                    or status['error'] is not None or not status['writer_finished']
                    or status['event_bytes'] != len(payload)):
                return False
            if any(status[k] != initial[k] for k in ('run_id','producer','pid')):
                return False
        incarnations = set()
        for index, row in enumerate(rows):
            if (row['schema'] != 'd1-event-v1' or row['seq'] != index
                    or any(row[k] != initial[k] for k in ('run_id','producer','pid'))):
                return False
            incarnations.add(row['producer_start_monotonic_ns'])
        return len(incarnations) <= 1
    except Exception:
        return False
