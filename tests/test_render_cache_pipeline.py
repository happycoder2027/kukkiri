"""Lossless rerender tests use generated pixels and deterministic fake models only."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from kukkiri import geometry, staged, streaming
from kukkiri.tracker import Track


class GeneratedFrames:
    device = "cpu"
    fps = 30.
    hw = (112, 160)

    def __init__(self, count=110, *, changed_source=False):
        rng = np.random.default_rng(42)
        texture = rng.integers(20, 150, (*self.hw, 3), dtype=np.uint8)
        self.values = [torch.from_numpy(((texture.astype(np.uint16) + fi % 13) % 200).astype(np.uint8))
                       for fi in range(count)]
        if changed_source:
            self.values[0][35, 25, 0] += 1

    def __getitem__(self, frame):
        return self.values[frame]

    def __len__(self):
        return len(self.values)

    def iter_batches(self):
        for start in range(0, len(self), 16):
            yield self.values[start:start + 16]

    def release(self, frame):
        pass


def track(number=0, *, count=110, mask_edit=False, moved=False):
    tr = Track(number)
    x = 15 if number == 0 else 110
    for fi in range(count):
        shift = 36 if moved and fi == 2 else 0
        tr.boxes[fi] = (x + shift, 25, x + 26 + shift, 59)
        mask = np.zeros(GeneratedFrames.hw, bool)
        mask[25:59, x + shift:x + 26 + shift] = True
        if mask_edit and fi == 12:
            mask[35:42, x + 8:x + 16] = False
            erased = np.zeros_like(mask)
            erased[35:42, x + 8:x + 16] = True
            tr.erase_masks[fi] = erased
        tr.masks[fi] = mask
    return tr


class DeterministicPrimary:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def restore_canvases(self, clips):
        self.calls.append([tuple(c.shape) for c in clips])
        output = []
        for clip in clips:
            array = clip.detach().cpu().numpy() if isinstance(clip, torch.Tensor) else clip
            # Depends on the entire clip (both earlier and later inputs), and
            # group cardinality, to expose incorrect reuse/rebatching.
            delta = 25 + int(array.astype(np.uint64).sum() % 47) + len(clips)
            output.append(((array.astype(np.uint16) + delta) % 256).astype(np.uint8))
        return output


class DeterministicLtx:
    canvas = 64
    needs_pixels = True

    def __init__(self):
        self.calls = []

    def restore_canvas(self, crops, lead=None):
        array = crops.detach().cpu().numpy() if isinstance(crops, torch.Tensor) else crops
        ref = lead.detach().cpu().numpy() if isinstance(lead, torch.Tensor) else lead
        self.calls.append(ref is not None)
        delta = 21 + int(array.astype(np.uint64).sum() % 47)
        if ref is not None:
            delta += int(ref.astype(np.uint64).sum() % 43)
        return ((array.astype(np.uint16) + delta) % 256).astype(np.uint8)

    def restore_clip(self, tr, sp, cc, lead=None):
        return self.restore_canvas(cc.crops, lead)


@pytest.fixture(autouse=True)
def cpu_pipeline(monkeypatch):
    monkeypatch.setenv("KUKKIRI_DEVICE", "cpu")
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(streaming, "CANVAS_SIZE", 64)


def cache_at(path):
    from kukkiri.render_cache import ClipCache
    return ClipCache(path, max_bytes=64 * 2**20)


NAMESPACE = {"model": "generated-checkpoint-A", "source": "generated-source", "policy": "deterministic-test"}


def render(cache, *, mask_edit=False, moved=False, changed_source=False, objects=1, use_ltx=False, namespace=None,history=None):
    frames = GeneratedFrames(changed_source=changed_source)
    source = streaming.JobSource(len(frames))
    tracks = [track(i, mask_edit=mask_edit and i == 0, moved=moved and i == 0) for i in range(objects)]
    jobs = []
    for tr in tracks:
        spans = geometry.clip_spans(0, len(frames) - 1)
        for span, weights in zip(spans, geometry.clip_weights(spans)):
            jobs.append((span[-1], tr, span, weights))
    for job in sorted(jobs, key=lambda job: (job[0], job[1].track_id)):
        source.put(job)
    source.close(len(frames))
    model = DeterministicPrimary()
    if use_ltx:
        model.ltx = DeterministicLtx()
        model.ltx_min_size = .01
    output = []
    touched = streaming.restore_stream(source, frames, model,
        lambda fi, frame: output.append(frame.cpu().numpy().copy()), min_ahead=1, temporal_smoothing=.6,
        clip_cache=cache, cache_namespace=namespace or NAMESPACE,cache_history=history)
    assert touched == set(range(len(frames))) and len(output) == len(frames)
    return np.stack(output), model, source


def test_warm_cache_skips_model_and_replays_identical_overlap_and_temporal_blending(tmp_path):
    cache = cache_at(tmp_path / "cache")
    cold, model, cold_source = render(cache)
    assert model.calls
    from kukkiri.reuse import percentages
    assert percentages(cold_source.timing['reuse'])['reused']==0.
    warm, model, warm_source = render(cache)
    assert not model.calls
    assert percentages(warm_source.timing['reuse'])['reused']==100.
    np.testing.assert_array_equal(warm, cold)


def test_review_stop_finishes_current_frame_keeps_ai_cache_and_stops_pipeline(tmp_path):
    from kukkiri.render_preview import PreviewStopped
    frames=GeneratedFrames(count=12)
    source=streaming.JobSource(len(frames))
    tr=track(count=12); sp=list(range(12))
    source.put((11,tr,sp,{fi:1. for fi in sp})); source.close(12)
    output=[]; cache=cache_at(tmp_path/'ai-cache')
    with pytest.raises(PreviewStopped,match='completed preview frames'):
        streaming.restore_stream(source,frames,DeterministicPrimary(),lambda fi,f:output.append(fi),
            clip_cache=cache,cache_namespace=NAMESPACE,stop_requested=lambda:len(output)>=3)
    assert output==[0,1,2] and cache.stats['writes']>0


def test_anchor_edits_reuse_model_clips_and_temporal_history_keeps_final_appearance(tmp_path):
    from kukkiri import appearance_anchor,mask_objects,mask_review as masks
    cache=cache_at(tmp_path/'ai-cache')
    source_path=tmp_path/'generated-source.mp4'; source_path.write_bytes(b'generated source metadata')
    project=masks.new_project(source_path,160,112,30.,12)
    ordinary=masks.add_region(project,0,[[.15,.2],[.4,.2],[.4,.7],[.15,.7]],0,11)
    obj=mask_objects.create(project,'Cup',0,12,[ordinary['id']]); ordinary['enabled']=False
    image=np.full((112,160,3),80,np.uint8)
    anchor=appearance_anchor.capture(project,obj['object_id'],0,image,strength=1.)
    def run(approved):
        frames=GeneratedFrames(count=12); source=streaming.JobSource(12)
        stats={'n_frames':0,'n_detections':0,'n_tracks':0,'tracks':[]}
        if approved: appearance_anchor.assign(project,obj['object_id'],anchor)
        masks.produce_jobs(project,frames,source,stats)
        model=DeterministicPrimary(); out=[]
        streaming.restore_stream(source,frames,model,lambda fi,f:out.append(f.numpy().copy()),
            temporal_smoothing=.9,clip_cache=cache,cache_namespace=NAMESPACE)
        return np.stack(out),model
    first,model=run(False); assert model.calls
    second,model=run(True); assert not model.calls
    assert not np.array_equal(first,second)
    assert np.all(second[:,35:60,30:50]==80)


@pytest.mark.parametrize('use_ltx',[False,True])
def test_actual_render_manifest_drives_metadata_only_preflight(tmp_path,monkeypatch,use_ltx):
    from kukkiri.cache_preflight import PlanHistory,profile_for,analyze
    from kukkiri import mask_review as masks
    from kukkiri.remaster import RemasterConfig
    source=tmp_path/'generated-identity.mp4'; source.write_bytes(b'Generated identity; never decoded')
    weights=tmp_path/'weights'; weights.mkdir(); (weights/'primary.pth').write_bytes(b'Generated fake model weights')
    cfg=RemasterConfig(batch=2,ltx=use_ltx,ltx_min_size=.01)
    # The deterministic fake LTX uses a tiny canvas to keep this CPU-only.
    layout=geometry.fixed_canvas_layout
    monkeypatch.setattr(geometry,'fixed_canvas_layout',lambda tr,sp,hw,size:layout(tr,sp,hw,64))
    project=masks.new_project(source,160,112,30.,110)
    tr=track()
    project['regions']=[{'id':'generated','label':'mosaic','enabled':True,'start':0,'end':109,'keyframes':[],
                        'samples':{str(fi):{'box':[b[0]/160,b[1]/112,b[2]/160,b[3]/112],
                                            'mask':masks.pack_mask(tr.masks[fi])} for fi,b in tr.boxes.items()}}]
    from kukkiri.render_cache import default_dir
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    cache=cache_at(default_dir(source))
    history=PlanHistory(cache.root,profile_for(source,weights,cfg,
        {'fps':30.,'stride':1,'scale_to':None,'offset_s':0.,'start_frame':0}))
    render(cache,history=history,use_ltx=use_ltx); history.save()
    if use_ltx:
        assert history.records[0]['parent_key'] is None
        assert history.records[1]['parent_key']==history.records[0]['key']
    report=analyze(project,source,weights,cfg)
    assert report['estimated_reusable_jobs']==2 and report['unknown_jobs']==report['estimated_new_jobs']==0
    assert report['estimated_reusable_frames']==report['blend_frames_total']==110


def test_interior_mask_edit_reuses_ai_but_replays_changed_alpha_and_temporal_state(tmp_path):
    cache = cache_at(tmp_path / "cache")
    original, _, _ = render(cache)
    edited, model, _ = render(cache, mask_edit=True)
    assert not model.calls
    fresh, _, _ = render(None, mask_edit=True)
    np.testing.assert_array_equal(edited, fresh)
    assert not np.array_equal(original[12], edited[12])
    np.testing.assert_array_equal(original[:12], edited[:12])


def test_changed_crop_reuses_unrelated_object_entries_with_original_batch_layout(tmp_path):
    cache = cache_at(tmp_path / "cache")
    render(cache, objects=2)
    previous_hits = cache.stats["hits"]
    edited, model, _ = render(cache, objects=2, moved=True)
    assert model.calls
    assert cache.stats["hits"] > previous_hits
    fresh, fresh_model, _ = render(None, objects=2, moved=True)
    np.testing.assert_array_equal(edited, fresh)
    assert model.calls[0] == fresh_model.calls[0]  # No rebatching just the miss.


def test_namespace_change_invalidates_model_jobs(tmp_path):
    cache = cache_at(tmp_path / "cache")
    render(cache)
    changed, model, _ = render(cache, namespace=dict(NAMESPACE, model="generated-checkpoint-B"))
    assert model.calls
    fresh, _, _ = render(None, namespace=dict(NAMESPACE, model="generated-checkpoint-B"))
    np.testing.assert_array_equal(changed, fresh)


def test_streaming_ltx_warm_cache_preserves_lead_and_changed_source_invalidates_successor(tmp_path):
    cache = cache_at(tmp_path / "cache")
    cold, model, _ = render(cache, use_ltx=True)
    assert model.ltx.calls == [False, True]
    warm, model, _ = render(cache, use_ltx=True)
    assert not model.ltx.calls
    np.testing.assert_array_equal(warm, cold)
    changed, model, _ = render(cache, use_ltx=True, changed_source=True)
    assert model.ltx.calls == [False, True]
    fresh, _, _ = render(None, use_ltx=True, changed_source=True)
    np.testing.assert_array_equal(changed, fresh)


def run_staged(cache, folder, *, changed_source=False):
    frames = GeneratedFrames(changed_source=changed_source)
    tr = track()
    events = []
    spans = geometry.clip_spans(0, len(frames) - 1)
    for span, weights in zip(spans, geometry.clip_weights(spans)):
        events.append(("job", (span[-1], tr, span, weights)))
    model = DeterministicLtx()
    results = staged.ltx_pass(events, frames, model, .01, folder,
                              clip_cache=cache, cache_namespace=NAMESPACE)
    return {key: staged._load_clip(path) for key, path in results.items()}, model


def test_staged_ltx_cache_matches_cold_outputs_and_hashes_actual_lead_pixels(tmp_path):
    cache = cache_at(tmp_path / "cache")
    cold, model = run_staged(cache, tmp_path / "cold")
    assert model.calls == [False, True]
    warm, model = run_staged(cache, tmp_path / "warm")
    assert not model.calls
    assert cold.keys() == warm.keys()
    for key in cold:
        np.testing.assert_array_equal(cold[key], warm[key])
    changed, model = run_staged(cache, tmp_path / "changed", changed_source=True)
    assert model.calls == [False, True]
    fresh, _ = run_staged(None, tmp_path / "fresh", changed_source=True)
    for key in changed:
        np.testing.assert_array_equal(changed[key], fresh[key])


def test_staged_ltx_reports_reuse_origin_to_replay(tmp_path):
    cache=cache_at(tmp_path/'cache')
    frames=GeneratedFrames(count=12)
    tr=track(count=12); span=list(range(12))
    events=[('job',(11,tr,span,{fi:1. for fi in span}))]
    for expected in (False,True):
        result=staged.ltx_pass(events,frames,DeterministicLtx(),.01,tmp_path/str(expected),
                               clip_cache=cache,cache_namespace=NAMESPACE)
        assert staged.ReplayLtx(result).reused[(0,0)] is expected


def test_fast_warm_replay_respects_frontier_with_a_concurrent_reviewed_mask_producer(tmp_path):
    from kukkiri import mask_review as masks
    cache = cache_at(tmp_path / "cache")
    def run():
        class SlowFrames(GeneratedFrames):
            def iter_batches(self):
                for frame in self.values:
                    time.sleep(.0005)
                    yield [frame]
        frames = SlowFrames()
        tr = track()
        h, w = frames.hw
        project = {"width": w, "height": h, "fps": frames.fps, "frames": len(frames), "cuts": [],
                   "regions": [{"id": "generated", "enabled": True, "label": "mosaic", "start": 0,
                                "end": len(frames) - 1, "keyframes": [], "samples": {
                                    str(fi): {"box": [b[0]/w, b[1]/h, b[2]/w, b[3]/h],
                                              "mask": masks.pack_mask(tr.masks[fi])}
                                    for fi, b in tr.boxes.items()}}]}
        source = streaming.JobSource(len(frames))
        stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
        producer = threading.Thread(target=masks.produce_jobs, args=(project, frames, source, stats))
        model = DeterministicPrimary()
        result = []
        producer.start()
        try:
            touched = streaming.restore_stream(source, frames, model,
                lambda fi, frame: result.append(frame.cpu().numpy().copy()), min_ahead=1,
                temporal_smoothing=.6, clip_cache=cache, cache_namespace=NAMESPACE)
        finally:
            producer.join(5)
        assert not producer.is_alive() and "error" not in stats
        assert touched == set(range(len(frames)))
        return np.stack(result), model
    cold, cold_model = run()
    warm, warm_model = run()
    assert cold_model.calls and not warm_model.calls
    np.testing.assert_array_equal(warm, cold)


@pytest.mark.parametrize('reset',[False,True])
def test_named_object_hidden_return_scene_cut_and_postcut_edit_replay_exactly(tmp_path,reset):
    from kukkiri import mask_review as masks
    cache = cache_at(tmp_path / "cache")
    def run(active_cache, edited=False):
        frames = GeneratedFrames()
        original = np.stack([frame.numpy().copy() for frame in frames.values])
        tr = track()
        h, w = frames.hw
        samples = {str(fi): {"box": [b[0]/w, b[1]/h, b[2]/w, b[3]/h], "mask": masks.pack_mask(tr.masks[fi])}
                   for fi, b in tr.boxes.items()}
        if edited:
            mask = tr.masks[82].copy()
            erased = np.zeros_like(mask)
            erased[35:42, 23:31] = True
            mask &= ~erased
            samples["82"]["mask"] = masks.pack_mask(mask)
            samples["82"]["erase_mask"] = masks.pack_mask(erased)
        project = {"width": w, "height": h, "fps": frames.fps, "frames": len(frames), "cuts": [70],
                   "regions": [{"id": "generated-object-region", "enabled": True, "label": "manual",
                                "start": 0, "end": len(frames)-1, "keyframes": [], "samples": samples,
                                "object_track": True, "object_id": "generated-A", "object_name": "Generated A",
                                "object_layer": 0, "object_gap_s": 5., "object_color": [80, 170, 255],
                                "hidden_ranges": [[30, 34]]}]}
        if reset: project['regions'][0]['history_breaks']=[32]
        source = streaming.JobSource(len(frames))
        stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
        masks.produce_jobs(project, frames, source, stats)
        assert "error" not in stats
        model = DeterministicPrimary()
        output = []
        touched = streaming.restore_stream(source, frames, model,
            lambda fi, frame: output.append(frame.cpu().numpy().copy()), min_ahead=1, temporal_smoothing=.6,
            clip_cache=active_cache, cache_namespace=NAMESPACE)
        assert touched == set(range(len(frames))) - set(range(30, 35))
        result = np.stack(output)
        np.testing.assert_array_equal(result[30:35], original[30:35])
        assert source.timing["temporal"].get("object_gap_reuses",0) == (0 if reset else 1)
        return result, model
    cold, cold_model = run(cache)
    warm, warm_model = run(cache)
    assert cold_model.calls and not warm_model.calls
    np.testing.assert_array_equal(cold, warm)
    edited, warm_model = run(cache, edited=True)
    fresh, _ = run(None, edited=True)
    assert not warm_model.calls
    np.testing.assert_array_equal(edited, fresh)
    np.testing.assert_array_equal(edited[:82], cold[:82])
    assert not np.array_equal(edited[82], cold[82])


def test_recovery_anchor_pipeline_fades_without_inference_rebuild_and_cold_matches_warm(tmp_path):
    from kukkiri import mask_review as masks,mask_objects as objects,appearance_anchor as anchors
    source_path=tmp_path/'generated-metadata.mp4'; source_path.write_bytes(b'generated identity')
    count=24
    project=masks.new_project(source_path,160,112,30.,count)
    obj=objects.create(project,'Generated liquid',0,count)
    front=objects.create(project,'Generated occluder',0,count)
    shape=np.zeros((112,160),bool); shape[20:80,20:80]=True
    for fi in range(count):
        masks.set_brush(obj,fi,shape,np.zeros_like(shape))
        cover=np.zeros_like(shape)
        if 3<=fi<=8: cover[20:80,50:80]=True
        masks.set_brush(front,fi,cover,np.zeros_like(shape))
    approved=np.full((112,160,3),230,np.uint8)
    anchor=anchors.capture(project,obj['object_id'],0,approved,strength=.8,mode='recovery',fade_s=.2)
    anchors.assign(project,obj['object_id'],anchor)
    cache=cache_at(tmp_path/'cache')
    def run(active_cache,fade):
        for r in project['regions']:
            if r.get('appearance_anchor'): r['appearance_anchor']['fade_s']=fade
        frames=GeneratedFrames(count)
        source=streaming.JobSource(count)
        stats={'n_tracks':0,'n_detections':0,'tracks':[]}
        masks.produce_jobs(project,frames,source,stats)
        assert 'error' not in stats
        model=DeterministicPrimary(); output=[]
        streaming.restore_stream(source,frames,model,lambda fi,frame:output.append(frame.numpy().copy()),
                                 min_ahead=1,temporal_smoothing=.4,clip_cache=active_cache,cache_namespace=NAMESPACE)
        return np.stack(output),model,source.timing
    cold,model,timing=run(cache,.2)
    assert model.calls and timing['appearance_anchors']['recovery_blended_frames']>0
    warm,model,_=run(cache,.2)
    assert not model.calls
    np.testing.assert_array_equal(cold,warm)
    edited,model,_=run(cache,.1)
    assert not model.calls  # Fade changes blending, not model inputs.
    fresh,_,_=run(None,.1)
    np.testing.assert_array_equal(edited,fresh)
    np.testing.assert_array_equal(edited[:9],cold[:9])
    np.testing.assert_array_equal(edited[18:],cold[18:])  # No anchored feedback remains.
    assert not np.array_equal(edited[10:15],cold[10:15])
