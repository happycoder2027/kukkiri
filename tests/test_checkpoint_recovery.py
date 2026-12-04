"""Crash recovery uses generated CPU frames and fake encoded byte segments only."""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest
import torch
from filelock import Timeout

from kukkiri import checkpoints, geometry, streaming
from kukkiri.render_cache import ClipCache
from kukkiri.tracker import Track


class InjectedCrash(RuntimeError):
    pass


class RawTestEncoder:
    """A byte recorder, deliberately not an image/video codec."""
    def __init__(self, stream):
        self.stream = stream

    def write(self, frame):
        assert frame.device.type == "cpu"
        self.stream.write(frame.numpy().tobytes())

    def close(self):
        self.stream.flush()

    def abort(self):
        pass


class GeneratedFrames:
    hw = (64, 96)
    device = "cpu"
    fps = 30.

    def __init__(self, count):
        rng = np.random.default_rng(932)
        texture = rng.integers(20, 150, (*self.hw, 3), dtype=np.uint8)
        self.values = [torch.from_numpy(((texture.astype(np.uint16)+fi%11)%200).astype(np.uint8))
                       for fi in range(count)]
        self.released = []

    def __len__(self): return len(self.values)
    def __getitem__(self, frame): return self.values[frame]
    def release(self, frame): self.released.append(frame)


class Primary:
    device = "cpu"

    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate

    def restore_canvases(self, clips):
        self.calls.append([len(c) for c in clips])
        if self.gate is not None and len(self.calls) == 2:
            assert self.gate.wait(5), "Checkpoint never advanced while next model group waited"
            raise InjectedCrash("generated power loss before next model output")
        result = []
        for clip in clips:
            array = clip.cpu().numpy() if isinstance(clip, torch.Tensor) else clip
            delta = 17+len(clips)+int(array.astype(np.uint64).sum()%37)
            result.append(((array.astype(np.uint16)+delta)%256).astype(np.uint8))
        return result


class Ltx:
    canvas = 64
    needs_pixels = True

    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate

    def restore_clip(self, tr, span, cc, lead=None):
        self.calls.append(lead is not None)
        if self.gate is not None and len(self.calls) == 3:
            assert self.gate.wait(5), "Checkpoint never advanced during LTX lead wait"
            raise InjectedCrash("generated power loss before next LTX clip")
        array = cc.crops.cpu().numpy()
        delta = 19+int(array.astype(np.uint64).sum()%37)
        if lead is not None: delta += int(lead.cpu().numpy().astype(np.uint64).sum()%31)
        return ((array.astype(np.uint16)+delta)%256).astype(np.uint8)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("KUKKIRI_DEVICE", "cpu")
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(streaming, "CANVAS_SIZE", 64)


def new_job(folder, count=300, cache=None):
    folder.mkdir(parents=True, exist_ok=True)
    cache = cache or ClipCache(folder/"ai-cache", max_bytes=64*2**20)
    identity = {"frames": count, "output_frames": count, "generated_test": "frozen-plan-v1"}
    return checkpoints.RecoveryJob(folder/"a.mp4", identity, cache, interval_s=10**9)


def raw_segments(job):
    size = np.prod((*GeneratedFrames.hw, 3))
    data = b"".join((job.root/part["name"]).read_bytes() for part in job.parts)
    assert len(data) % size == 0
    return np.frombuffer(data, np.uint8).reshape(-1, *GeneratedFrames.hw, 3).copy()


def run_pipeline(job, *, use_ltx=False, crash=False, checkpoint_at=100):
    count = job.identity["frames"]
    frames = GeneratedFrames(count)
    source = streaming.JobSource(count, resume_frame=job.resume_frame)
    tr = Track(0)
    for fi in range(count):
        tr.boxes[fi] = (18, 15, 54, 49)
        mask = np.zeros(frames.hw, bool)
        mask[15:49, 18:54] = True
        tr.masks[fi] = mask
    spans = geometry.clip_spans(0, count-1)
    for span, weights in zip(spans, geometry.clip_weights(spans)):
        source.put((span[-1], tr, span, weights))
    source.close(count)
    gate = threading.Event() if crash else None
    model = Primary(None if use_ltx else gate)
    if use_ltx:
        model.ltx = Ltx(gate)
        model.ltx_min_size = .01
    writer = checkpoints.SegmentWriter(job, RawTestEncoder, "h264")
    original_after = job.after_frame
    def checkpoint(next_frame, temporal, touched, *, force=False):
        if next_frame == checkpoint_at:
            original_after(next_frame, temporal, touched, force=True)
            if gate is not None: gate.set()
        elif force:
            original_after(next_frame, temporal, touched, force=True)
    job.after_frame = checkpoint
    history = checkpoints.HistoryRecorder(job)
    try:
        touched = streaming.restore_stream(source, frames, model, lambda fi, frame: writer.write(frame),
            min_ahead=1, temporal_smoothing=.6, clip_cache=job.cache,
            cache_namespace={"generated_checkpoint_test": True}, cache_history=history, checkpoint=job)
        writer.close()
        return raw_segments(job), model, touched, frames
    except BaseException:
        source.abort()
        writer.abort()
        raise


@pytest.mark.parametrize("use_ltx", [False, True])
def test_crash_resume_replays_seam_and_exact_temporal_state_after_cache_clear(tmp_path, use_ltx):
    reference = new_job(tmp_path/"reference")
    try:
        expected, _, expected_touched, _ = run_pipeline(reference, use_ltx=use_ltx)
    finally:
        reference.release()
    interrupted = new_job(tmp_path/"recovery")
    cache = interrupted.cache
    try:
        with pytest.raises(InjectedCrash): run_pipeline(interrupted, use_ltx=use_ltx, crash=True)
        assert interrupted.current["next_frame"] == 100
    finally:
        interrupted.release()
    cache.clear()  # Recovery pins are outside normal cache eviction/clear.
    resumed = new_job(tmp_path/"recovery", cache=cache)
    try:
        assert resumed.resume_frame == 100
        actual, model, touched, frames = run_pipeline(resumed, use_ltx=use_ltx)
        np.testing.assert_array_equal(actual, expected)
        assert touched == expected_touched == set(range(300))
        assert resumed.current["next_frame"] == 300
        if use_ltx:
            assert model.ltx.calls and all(model.ltx.calls)  # Reconstructed incoming LTX reference.
        else:
            assert model.calls == [[48], [96]]  # Original B/slot grouping, no prefix AI.
    finally:
        resumed.release()


def commit_small(job, next_frame):
    if job.writer is None: checkpoints.SegmentWriter(job, RawTestEncoder, "h264")
    job.writer.write(torch.zeros((*GeneratedFrames.hw, 3), dtype=torch.uint8))
    job.after_frame(next_frame, None, set(range(next_frame)), force=True)


def test_corrupt_newest_generation_uses_previous_valid_generation(tmp_path):
    job = new_job(tmp_path/"source", count=3)
    try:
        commit_small(job, 1)
        commit_small(job, 2)
        manifests = sorted(job.root.glob("checkpoint-*.json"))
        assert len(manifests) == 2
        latest = json.loads(manifests[-1].read_text())
        (job.root/latest["parts"][-1]["name"]).write_bytes(b"generated corruption")
    finally:
        job.release()
    restored = new_job(tmp_path/"source", count=3)
    try:
        assert restored.resume_frame == 1
        assert len(restored.parts) == 1
    finally:
        restored.release()


def test_manifest_publish_failure_keeps_previous_committed_generation(tmp_path, monkeypatch):
    job = new_job(tmp_path/"source", count=3)
    try:
        commit_small(job, 1)
        atomic = checkpoints._atomic
        def fail(path, data):
            if path.name.startswith("checkpoint-"): raise OSError("generated interruption before publication")
            return atomic(path, data)
        monkeypatch.setattr(checkpoints, "_atomic", fail)
        with pytest.raises(OSError, match="before publication"): commit_small(job, 2)
    finally:
        job.release()
    restored = new_job(tmp_path/"source", count=3)
    try:
        assert restored.resume_frame == 1 and len(restored.parts) == 1
    finally:
        restored.release()


def test_recovery_session_is_exclusive_for_the_same_source_and_identity(tmp_path):
    first = new_job(tmp_path/"source")
    try:
        with pytest.raises(Timeout): new_job(tmp_path/"source")
    finally:
        first.release()


def test_recommit_after_fallback_retains_two_valid_generations_not_a_corrupt_one(tmp_path):
    folder = tmp_path/"source"
    job = new_job(folder, count=4)
    try:
        commit_small(job, 1)
        commit_small(job, 2)
        latest = json.loads(sorted(job.root.glob("checkpoint-*.json"))[-1].read_text())
        (job.root/latest["parts"][-1]["name"]).write_bytes(b"generated damaged newest segment")
    finally:
        job.release()
    recovered = new_job(folder, count=4)
    try:
        assert recovered.resume_frame == 1
        commit_small(recovered, 2)
        latest = json.loads(sorted(recovered.root.glob("checkpoint-*.json"))[-1].read_text())
        (recovered.root/latest["parts"][-1]["name"]).write_bytes(b"generated second independent damage")
    finally:
        recovered.release()
    fallback = new_job(folder, count=4)
    try:
        assert fallback.resume_frame == 1
    finally:
        fallback.release()


def test_no_valid_generation_fails_explicitly_preserves_files_and_releases_lock(tmp_path):
    folder = tmp_path/"source"
    job = new_job(folder, count=3)
    try:
        commit_small(job, 1)
        commit_small(job, 2)
        root = job.root
        manifests = list(root.glob("checkpoint-*.json"))
        for path in manifests: path.write_text("{generated partial manifest", encoding="utf-8")
    finally:
        job.release()
    with pytest.raises(RuntimeError, match="No valid recovery checkpoint"):
        new_job(folder, count=3)
    assert all(path.exists() for path in manifests)
    from filelock import FileLock
    with FileLock(str(root/"recovery.lock"), timeout=0):
        pass


def test_resume_prefix_release_preserves_original_reviewed_job_spans_and_crossing_geometry():
    from kukkiri import mask_review as masks
    class ProducerFrames(GeneratedFrames):
        def __init__(self, count):
            super().__init__(count)
            self._low = 0
        def release(self, frame):
            super().release(frame)
            self._low = max(self._low, frame+1)
        def iter_batches(self):
            for start in range(0, len(self), 16):
                yield self.values[start:start+16]
        def stop(self): pass
    project = {"width": 96, "height": 64, "fps": 30., "frames": 300, "cuts": [],
               "regions": [{"id": "generated", "enabled": True, "label": "manual", "start": 0,
                            "end": 299, "keyframes": [{"frame": 0, "points": [[.2,.2],[.5,.2],[.5,.7],[.2,.7]]}]}]}
    def plan(resume_frame):
        frames = ProducerFrames(300)
        source = streaming.JobSource(300, resume_frame=resume_frame)
        stats = {"n_tracks": 0, "n_detections": 0, "tracks": []}
        masks.produce_jobs(project, frames, source, stats)
        assert "error" not in stats
        jobs = []
        while (item := source.q.get_nowait()) is not None:
            jobs.append(item)
        return jobs, frames
    original, _ = plan(0)
    resumed, frames = plan(100)
    assert [job[2] for job in resumed] == [job[2] for job in original]
    assert frames._low >= 100  # Prefix pixel buffers can be released.
    for _, tr, span, _ in resumed:
        if span[0] < 100 <= span[-1]:
            for fi in span:
                geometry.frame_window(tr, fi, frames.hw, 64)


@pytest.mark.parametrize('damage',['checksum','cursor','missing','dimensions','strength'])
def test_semantic_or_manifest_corruption_falls_back_before_restoration(tmp_path,damage):
    from kukkiri.checkpoint_state import read_state,write_state
    from kukkiri.temporal import TemporalStabilizer
    cache=ClipCache(tmp_path/'cache')
    ident={'frames':3,'output_frames':3,'options':{'temporal_smoothing':.6},'hw':[64,96]}
    source=tmp_path/'a.mp4'
    job=checkpoints.RecoveryJob(source,ident,cache,interval_s=10**9)
    try:
        writer=checkpoints.SegmentWriter(job,RawTestEncoder,'h264')
        temporal=TemporalStabilizer(.6)
        for n in (1,2):
            frame=torch.full((64,96,3),30,dtype=torch.uint8)
            temporal.begin_frame(n-1,frame); writer.write(frame)
            job.after_frame(n,temporal,set(range(n)),force=True)
        latest=sorted(job.root.glob('checkpoint-*.json'))[-1]
        data=json.loads(latest.read_text())
        if damage=='checksum': data['next_frame']=3
        else:
            directory=job.root/data['generation']
            state=read_state(directory,data['state'])
            if damage=='cursor': state['temporal']['fi']=0
            elif damage=='missing': state['temporal']=None
            elif damage=='dimensions': state['temporal']['hw']=(96,64)
            else: state['temporal']['strength']=.5
            data['state']=write_state(directory,state)
            data=checkpoints._sealed(data)
        checkpoints._atomic(latest,data)
    finally: job.release()
    recovered=checkpoints.RecoveryJob(source,ident,cache,interval_s=10**9)
    try: assert recovered.resume_frame==1
    finally: recovered.release()


def test_optional_completion_marker_failure_preserves_recovery_without_failing_output(tmp_path,monkeypatch):
    job=new_job(tmp_path/'source',count=3)
    try:
        commit_small(job,1)
        atomic=checkpoints._atomic
        def fail(path,data):
            if path.name=='completed.json': raise PermissionError('generated marker lock')
            return atomic(path,data)
        monkeypatch.setattr(checkpoints,'_atomic',fail)
        job.complete()
        assert list(job.root.glob('checkpoint-*.json'))
    finally: job.release()


def test_reviewed_prefix_decode_passes_a_resume_frame_beyond_the_bounded_pixel_window():
    from kukkiri import mask_review as masks
    import queue
    class BoundedFrames:
        hw, fps = (64, 96), 30.
        def __init__(self):
            self._cv = threading.Condition()
            self._buf = {}
            self._low = self.decoded = 0
            self._stopped = False
            self.max_buffered = 0
        def iter_batches(self):
            for fi in range(300):
                with self._cv:
                    while len(self._buf) >= 128 and not self._stopped: self._cv.wait(.05)
                    if self._stopped: return
                    value = torch.full((*self.hw, 3), fi%255, dtype=torch.uint8)
                    self._buf[fi] = value
                    self.decoded += 1
                    self.max_buffered = max(self.max_buffered, len(self._buf))
                yield [value]
        def release(self, frame):
            with self._cv:
                self._buf.pop(frame, None)
                self._low = max(self._low, frame+1)
                self._cv.notify_all()
        def stop(self):
            with self._cv:
                self._stopped = True
                self._cv.notify_all()
    frames = BoundedFrames()
    project = {"width": 96, "height": 64, "fps": 30., "frames": 300, "cuts": [],
               "regions": [{"id": "generated", "enabled": True, "label": "manual", "start": 0,
                            "end": 299, "keyframes": [{"frame": 0, "points": [[.2,.2],[.5,.2],[.5,.7],[.2,.7]]}]}]}
    source = streaming.JobSource(300, resume_frame=220)
    stats = {"n_tracks": 0, "n_detections": 0, "tracks": []}
    producer = threading.Thread(target=masks.produce_jobs, args=(project, frames, source, stats), daemon=True)
    producer.start()
    received = []
    deadline = time.monotonic()+3
    try:
        while time.monotonic() < deadline:
            try: item = source.q.get(timeout=.05)
            except queue.Empty: continue
            if item is None: break
            received.append(item)
        producer.join(.2)
        assert not producer.is_alive(), "Resume deadlocked decoding prefix before frame220"
        assert "error" not in stats and frames.decoded == 300
        assert frames._low == 220 and frames.max_buffered <= 128
        assert [job[2] for job in received] == geometry.clip_spans(0, 299)
    finally:
        frames.stop(); source.abort(); producer.join(2)
