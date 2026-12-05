"""Detection results -> tracks -> compressed mask regions, in a thread or its own process.

The scan's main interpreter decodes, prepares and submits frames to the GPU.
Tracking, mask encoding and region assembly are CPU-heavy Python and used to
share that interpreter's lock, which capped throughput well below the GPU.
``ResultsProcess`` runs the same ``ScanResults`` code in a child process fed
by a pipe; ``ScanResults`` itself is still used in-thread for short scans and
as the reference behaviour. Both produce identical regions.
"""
from __future__ import annotations

import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Spawning a child imports torch (~2 s); only long scans gain from it.
MIN_PROCESS_FRAMES = 6000
MAX_IN_FLIGHT = 8  # batches sent but not yet tracked (bounds memory and progress lag)


def use_process(frames):
    setting = os.environ.get('KUKKIRI_DETECT_RESULTS_PROCESS', 'auto')
    if setting == '0': return False
    if setting == '1': return True
    return frames >= MIN_PROCESS_FRAMES


class ScanResults:
    def __init__(self, *, width, height, first, object_slots, gap, separate_instances, parallel_split, background):
        from kukkiri.tracker import GappedTracker
        self.width, self.height, self.fi = width, height, first
        self.object_slots = object_slots
        if object_slots:
            from kukkiri.mask_instances import SlotTracker
            self.tracker = SlotTracker(object_slots, (height, width), max_gap=gap, parallel_split=parallel_split)
        else:
            self.tracker = GappedTracker(max_gap=gap, min_length=1, separate_instances=separate_instances)
        self.regions, self.encoded, self.cuts, self.pending_masks = {}, {}, [], []
        self.encoded_payloads = {}
        self.timings = dict(tracking_s=0., mask_encode_s=0.)
        self.slot_pool = None
        if object_slots and self.tracker.prepare_workers:
            self.slot_pool = ThreadPoolExecutor(self.tracker.prepare_workers, thread_name_prefix='slot-components')
            self.timings['slot_prepare_wait_s'] = 0.
        self.mask_encoder = ThreadPoolExecutor(2, thread_name_prefix='detection-mask-encode') if background else None

    @staticmethod
    def _encode_mask(mask):
        from kukkiri.mask_review import pack_mask
        started = time.perf_counter()
        return pack_mask(mask), time.perf_counter()-started

    def collect(self, track):
        from kukkiri.mask_review import pack_mask
        from kukkiri.tracker import is_face_track
        r = self.regions.setdefault(track.track_id, {"id": f"auto-{track.track_id}", "label": "mosaic", "enabled": True,
                                                     "start": track.start, "end": track.end, "samples": {}, "keyframes": []})
        r["label"] = "face" if is_face_track(track) else "mosaic"
        r["enabled"] = r["label"] != "face"
        r["end"] = track.end
        if track.seen[-1] != r.get("last_seen", -1):
            r["observations"] = r.get("observations", 0) + 1
            r["last_seen"] = track.seen[-1]
            r["latest_score"] = round(track.score - r.get("total_score", 0.), 4)
            r["total_score"] = track.score
        for f in track.boxes:
            b = track.boxes[f]
            mask = track.masks.get(f)
            cache = self.encoded.setdefault(track.track_id, {})
            cached = cache.get(f)
            if cached is not None and cached[0] == b and cached[1] is mask:
                continue  # Repack only new/repaired masks, not the whole lookback.
            box = [max(0., min(1., b[0] / self.width)), max(0., min(1., b[1] / self.height)),
                   max(0., min(1., b[2] / self.width)), max(0., min(1., b[3] / self.height))]
            if box[0] < box[2] and box[1] < box[3]:
                previous = r["samples"].get(str(f), {})
                sample = {"box": box, "mask": None, "score": previous.get("score", r["latest_score"]),
                          "interpolated": f not in track.seen}
                if self.mask_encoder is not None:
                    self.pending_masks.append((sample, self.mask_encoder.submit(self._encode_mask, mask)))
                else: sample['mask'] = pack_mask(mask)
                r["samples"][str(f)] = sample
                if self.object_slots and (track.track_id, f) in self.tracker.estimates:
                    r['samples'][str(f)]['estimated_split'] = True
                cache[f] = (b, mask)

    def accept(self, cuts, detections):
        prepared = None
        if self.slot_pool is not None:
            from kukkiri.mask_instances import prepare_slot_batch
            prepared = prepare_slot_batch(detections, self.slot_pool)
        tracker, encoded = self.tracker, self.encoded
        for cut, dets in zip(cuts, detections):
            if cut and self.fi:
                self.cuts.append(self.fi)
                for track in tracker.finish():
                    self.collect(track); encoded.pop(track.track_id, None)
            if prepared is not None:
                started = time.perf_counter()
                components = next(prepared)
                self.timings['slot_prepare_wait_s'] += time.perf_counter()-started
                closed = tracker.push(self.fi, dets, prepared=components)
            else:
                closed = tracker.push(self.fi, [d for d in dets if d.label in (0, 2)])
            for track in closed+tracker.active: self.collect(track)
            for track in closed: encoded.pop(track.track_id, None)
            for track in tracker.active:
                keep = min(track.seen[-3:])
                track.boxes = {f: b for f, b in track.boxes.items() if f >= keep}
                track.masks = {f: m for f, m in track.masks.items() if f >= keep}
                track.raw_boxes = {f: b for f, b in track.raw_boxes.items() if f >= keep}
                track.seen = track.seen[-3:]
                encoded[track.track_id] = {f: value for f, value in encoded.get(track.track_id, {}).items() if f >= keep}
            self.fi += 1

    def flush_masks(self):
        # A batch is never published with placeholders. Only this object
        # writes the regions; encoding workers receive immutable mask arrays.
        for sample, future in self.pending_masks:
            sample['mask'], elapsed = future.result()
            self.timings['mask_encode_s'] += elapsed
            if sample['mask'] is not None:
                h, w = sample['mask']['shape']
                self.encoded_payloads[(h, w, sample['mask']['data'])] = (h, w)
        self.pending_masks.clear()

    def consume(self, first, cuts, detections):
        if first != self.fi: raise ValueError('Detection result queue is out of order')
        started = time.perf_counter()
        self.accept(cuts, detections)
        self.flush_masks()
        self.timings['tracking_s'] += time.perf_counter()-started
        return self.fi

    def drain(self):
        return self.fi

    def finish(self):
        for track in self.tracker.finish():
            self.collect(track)
        self.flush_masks()
        return self.summary()

    def stage_timing(self):
        return dict(self.timings, **(self.tracker.timing if self.object_slots else {}))

    def summary(self, *, payloads=True):
        result = dict(fi=self.fi, regions=self.regions, cuts=self.cuts, timings=self.stage_timing())
        if payloads: result['encoded_payloads'] = self.encoded_payloads
        if self.object_slots:
            result.update(dropped=self.tracker.dropped, estimated_frames=len({fi for _, fi in self.tracker.estimates}))
        return result

    def close(self):
        try:
            if self.mask_encoder is not None: self.mask_encoder.shutdown(wait=True, cancel_futures=True)
        finally:
            try:
                if self.slot_pool is not None: self.slot_pool.shutdown(wait=True, cancel_futures=True)
            finally:
                if self.object_slots: self.tracker.close()


def _serve(connection, options):
    """Child process loop: batches in, frame counters out, the regions at the end."""
    results = None
    try:
        import torch
        torch.set_num_threads(1)
        results = ScanResults(**options, background=True)
        # Read (and unpickle) the next batches while this one is tracked, so
        # the scan's sender never waits for the pipe. The sender bounds how
        # many batches are in flight; this thread only ever receives.
        import queue, threading
        inbox = queue.Queue()

        def receive():
            try:
                while True:
                    message = connection.recv()
                    inbox.put(message)
                    if message[0] != 'batch': return
            except BaseException as error:
                inbox.put(('lost', error))
        threading.Thread(target=receive, name='kukkiri-results-receive', daemon=True).start()
        connection.send(('ready', None))
        while True:
            message = inbox.get()
            kind = message[0]
            if kind == 'lost':
                return  # the scan closed its end
            if kind == 'batch':
                _, first, cuts, detections = message
                connection.send(('tracked', (results.consume(first, cuts, detections), results.stage_timing())))
            elif kind == 'finish':
                results.finish()
                # The coordinator rebuilds the payload cache from the regions.
                connection.send(('done', results.summary(payloads=False)))
                return
            else:
                return
    except BaseException:
        try: connection.send(('error', traceback.format_exc()))
        except Exception: pass
    finally:
        if results is not None: results.close()
        connection.close()


class ResultsProcess:
    """``ScanResults`` in a child process; batches are pickled over a pipe.

    ``consume`` returns the last tracked frame known so far and blocks only
    while ``MAX_IN_FLIGHT`` batches are outstanding.
    """

    def __init__(self, **options):
        # A plain ``python -m`` child, not multiprocessing's spawn: spawn
        # re-imports the caller's main script, which may run a whole scan.
        import json, subprocess, sys, threading
        from multiprocessing.connection import Listener
        key = os.urandom(32)
        self.listener = Listener(authkey=key)
        self.connection = None
        self._accept_error = None
        package_root = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [package_root, os.environ.get('PYTHONPATH')])))
        try:
            self.process = subprocess.Popen([sys.executable, '-m', 'kukkiri.scan_results'], stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, env=env,  # stdout belongs to the worker protocol
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.process.stdin.write(json.dumps(dict(address=self.listener.address, key=key.hex(), options=options)).encode())
            self.process.stdin.close()
        except BaseException:
            self.listener.close()
            if getattr(self, 'process', None) is not None: self.process.kill()
            raise

        def accept():
            try: self.connection = self.listener.accept()
            except BaseException as error: self._accept_error = error
        self._accepting = threading.Thread(target=accept, name='kukkiri-results-accept', daemon=True)
        self._accepting.start()
        self.fi = options['first']
        self.outstanding = 0
        self.started = False
        self.send_s = 0.
        self.ready_wait_s = 0.
        self.spawned = time.perf_counter()
        self.startup_s = 0.
        self._timing = {}

    def _receive(self):
        try:
            kind, value = self.connection.recv()
        except (EOFError, OSError):
            raise RuntimeError('Detection result process stopped unexpectedly') from None
        if kind == 'error':
            raise RuntimeError('Detection result process failed:\n'+value)
        return kind, value

    def wait_ready(self):
        if not self.started:
            started = time.perf_counter()
            while self._accepting.is_alive():
                self._accepting.join(.1)
                if self._accepting.is_alive() and self.process.poll() is not None:
                    raise RuntimeError(f'Detection result process exited during start-up (code {self.process.returncode})')
            if self.connection is None:
                raise RuntimeError('Detection result process did not connect') from self._accept_error
            kind, _ = self._receive()
            if kind != 'ready': raise RuntimeError('Detection result process did not start')
            self.started = True
            self.ready_wait_s = time.perf_counter()-started
            self.startup_s = time.perf_counter()-self.spawned

    def _drain(self, block):
        while self.outstanding and (block or self.connection.poll()):
            kind, value = self._receive()
            if kind == 'tracked':
                (self.fi, self._timing), self.outstanding = value, self.outstanding-1
            block = block and self.outstanding >= MAX_IN_FLIGHT

    def consume(self, first, cuts, detections):
        self.wait_ready()
        started = time.perf_counter()
        try:
            self.connection.send(('batch', first, list(cuts), detections))
        except (BrokenPipeError, OSError):
            while True: self._receive()  # raises the child's own error
        self.send_s += time.perf_counter()-started
        self.outstanding += 1
        self._drain(block=self.outstanding >= MAX_IN_FLIGHT)
        return self.fi

    def drain(self):
        """Wait until every sent batch is tracked; returns the tracked frame count."""
        while self.outstanding:
            self._drain(block=True)
        return self.fi

    def stage_timing(self):
        return dict(self._timing, results_send_s=self.send_s, results_ready_wait_s=self.ready_wait_s,
                    results_startup_s=self.startup_s)

    def finish(self):
        from kukkiri.mask_review import _deflated_payload_shapes
        self.wait_ready()
        self.drain()
        self.connection.send(('finish',))
        kind, value = self._receive()
        if kind != 'done': raise RuntimeError('Detection result process ended unexpectedly')
        self.fi = value['fi']
        value['encoded_payloads'] = _deflated_payload_shapes(value['regions'].values())
        self._timing = value['timings']
        return value

    def close(self):
        import subprocess
        try:
            if self.process.poll() is None and self.connection is not None:
                try: self.connection.send(('close',))
                except (OSError, BrokenPipeError): pass
                try: self.process.wait(5)
                except subprocess.TimeoutExpired: pass
            if self.process.poll() is None:
                self.process.kill(); self.process.wait(5)
        finally:
            if self.connection is not None: self.connection.close()
            self.listener.close()


def _main():
    import json, sys
    from multiprocessing.connection import Client
    setup = json.loads(sys.stdin.read())
    _serve(Client(setup['address'], authkey=bytes.fromhex(setup['key'])), setup['options'])


if __name__ == '__main__':
    _main()
