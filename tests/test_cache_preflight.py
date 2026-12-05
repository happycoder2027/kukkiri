"""Cache reuse estimates inspect generated mask metadata, never source pixels."""
from dataclasses import replace
import copy
import json
import os
import struct

import pytest

from kukkiri.geometry import ClipCanvas
from kukkiri.remaster import RemasterConfig


def canvas(first=0, stop=96, *, x=0):
    frames = list(range(first, stop))
    return ClipCanvas(frames, [(x, 10, x+48, 58)] * len(frames), (4/3, 4/3),
                      [(64, 64)] * len(frames), [(0, 0)] * len(frames), None)


def spec(cc=None, *, route="primary", group=None):
    from kukkiri.cache_preflight import describe
    return describe(cc or canvas(), route, group_policy=group)


def job(description, parent=None):
    return {"spec": description, "parent": parent}


def record(description, key="a"*64, parent_key=None):
    return {"spec": description, "key": key, "parent_key": parent_key}


def estimate(jobs, records, keys=(), total=110):
    from kukkiri.cache_preflight import estimate_plan
    return estimate_plan(jobs, records, set(keys), total)


def test_no_history_means_unknown_not_a_claim_that_model_work_is_new():
    report = estimate([job(spec())], [])
    assert report["estimated_reusable_jobs"] == report["estimated_new_jobs"] == 0
    assert report["unknown_jobs"] == 1
    assert report["unknown_frames"] == 96
    assert report["blend_frames_total"] == 110


def test_matching_geometry_and_available_record_estimates_reuse_but_still_blends_every_frame():
    description = spec()
    report = estimate([job(description)], [record(description)], ["a"*64])
    assert report["estimated_reusable_jobs"] == 1
    assert report["estimated_reusable_frames"] == 96
    assert report["estimated_new_jobs"] == report["unknown_jobs"] == 0
    assert report["blend_frames_total"] == 110


def test_evicted_matching_entry_is_new_work_not_reusable():
    description = spec()
    report = estimate([job(description)], [record(description)])
    assert report["estimated_new_jobs"] == 1
    assert report["estimated_new_frames"] == 96
    assert report["estimated_reusable_jobs"] == report["unknown_jobs"] == 0


def test_changed_crop_is_new_and_unrelated_object_is_reusable_on_the_same_frames():
    a, b = spec(canvas(x=0)), spec(canvas(x=90))
    report = estimate([job(spec(canvas(x=16))), job(b)], [record(a), record(b, "b"*64)], ["a"*64, "b"*64])
    assert report["estimated_new_jobs"] == report["estimated_reusable_jobs"] == 1
    # A single processing frame may mix restored object A with cached object B.
    # Its timeline category is new; the job count still communicates B's reuse.
    assert report["estimated_new_frames"] == 96
    assert report["estimated_reusable_frames"] == 0
    assert report["partial_reuse_frames"] == 96


def test_engine_batch_change_is_unknown_instead_of_a_false_reuse_or_miss():
    old = spec(group={"group_size": 2, "slot": 0, "primary_batch": 8})
    changed = spec(group={"group_size": 2, "slot": 0, "primary_batch": 4})
    report = estimate([job(changed)], [record(old)], ["a"*64])
    assert report["unknown_jobs"] == 1
    assert report["estimated_new_jobs"] == report["estimated_reusable_jobs"] == 0


def test_a_clip_moved_to_another_batch_slot_is_still_reusable():
    # An edit earlier in the video shifts every later clip to another slot.
    old = spec(group={"group_size": 8, "slot": 3, "length_group_size": 8, "length_slot": 3, "primary_batch": 8})
    moved = spec(group={"group_size": 5, "slot": 0, "length_group_size": 5, "length_slot": 0, "primary_batch": 8})
    report = estimate([job(moved)], [record(old)], ["a"*64])
    assert report["estimated_reusable_jobs"] == 1


def test_plans_recorded_with_slots_still_match(tmp_path):
    from kukkiri import cache_preflight
    profile = {"format": 1}
    full = {"group_size": 8, "slot": 3, "length_group_size": 8, "length_slot": 3, "primary_batch": 8}
    legacy = dict(spec(), group_policy=full)
    path = tmp_path / ("plan-v1-" + cache_preflight._digest(profile) + ".kplan")
    path.write_text(json.dumps({"format": 1, "profile": profile, "records": [record(legacy)], "complete": True}))
    records = cache_preflight._read(tmp_path, profile)["records"]
    report = estimate([job(spec(group=dict(full, slot=0)))], records, ["a"*64])
    assert report["estimated_reusable_jobs"] == 1


def test_ltx_chain_reuses_only_when_its_recorded_parent_key_is_still_available_and_matching():
    a = spec(canvas(0, 96), route="ltx")
    b = spec(canvas(84, 110), route="ltx")
    jobs = [job(a), job(b, 0)]
    records = [record(a), record(b, "b"*64, "a"*64)]
    reused = estimate(jobs, records, ["a"*64, "b"*64])
    assert reused["estimated_reusable_jobs"] == 2
    assert reused["estimated_reusable_frames"] == 110  # Unique timeline, overlap counted once.
    evicted_parent = estimate(jobs, records, ["b"*64])
    assert evicted_parent["estimated_new_jobs"] == evicted_parent["unknown_jobs"] == 1
    assert evicted_parent["estimated_new_frames"] == 96
    assert evicted_parent["unknown_frames"] == 14
    assert evicted_parent["estimated_reusable_jobs"] == 0


def test_changed_ltx_crop_propagates_uncertainty_into_the_next_matching_clip():
    a = spec(canvas(0, 96), route="ltx")
    b = spec(canvas(84, 110), route="ltx")
    jobs = [job(spec(canvas(0, 96, x=8), route="ltx")), job(b, 0)]
    report = estimate(jobs, [record(a), record(b, "b"*64, "a"*64)], ["a"*64, "b"*64])
    assert report["estimated_new_jobs"] == report["unknown_jobs"] == 1
    assert report["estimated_reusable_jobs"] == 0


def test_estimator_finds_an_available_candidate_when_an_older_matching_key_was_evicted():
    description = spec()
    report = estimate([job(description)], [record(description), record(description, "b"*64)], ["b"*64])
    assert report["estimated_reusable_jobs"] == 1


def test_profile_is_cpu_only_tracks_source_weights_and_sampling_but_not_smoothing(tmp_path, monkeypatch):
    import torch
    from kukkiri.cache_preflight import profile_for
    source = tmp_path / "generated-identity-only.mp4"
    source.write_bytes(b"Generated identity only. Never decoded.")
    weights = tmp_path / "weights"
    weights.mkdir()
    checkpoint = weights / "restorer.safetensors"
    checkpoint.write_bytes(b"Generated weights metadata only. Never loaded.")
    def forbidden(*args, **kwargs): pytest.fail("Preflight must not initialize CUDA or load a model")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_name", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    cfg = RemasterConfig(ltx=False)
    sampling = {"stride": 1, "frame_range": [0, 110], "fps": 30.}
    before = profile_for(source, weights, cfg, sampling)
    assert before == profile_for(source, weights, replace(cfg, temporal_smoothing=.8), sampling)
    assert before != profile_for(source, weights, cfg, dict(sampling, stride=2))
    checkpoint.write_bytes(b"Generated replacement checkpoint with a different file revision.")
    assert before != profile_for(source, weights, cfg, sampling)
    source.write_bytes(b"Generated source identity changed, without decoding pixels.")
    assert before != profile_for(source, weights, cfg, sampling)


def test_analysis_uses_saved_project_metadata_and_selected_period_without_video_decoding(tmp_path, monkeypatch):
    import cv2
    import torch
    from kukkiri import mask_review as masks, render_identity, video_io
    from kukkiri.cache_preflight import analyze
    source = tmp_path / "generated-identity-only.mp4"
    source.write_bytes(b"Not a video. Metadata planning must never decode it.")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "restorer.safetensors").write_bytes(b"Generated weights metadata only.")
    project = masks.new_project(source, 160, 112, 10., 20)
    masks.add_region(project, 0, [[.2,.2], [.4,.2], [.4,.5], [.2,.5]], 0, 19)
    before = copy.deepcopy(project)
    def forbidden(*args, **kwargs): pytest.fail("Preflight decoded source pixels or initialized GPU/model state")
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(video_io, "probe", forbidden)
    monkeypatch.setattr(render_identity, "model_namespace", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    report = analyze(project, source, weights, RemasterConfig(), cache_root=tmp_path / "cache",
                     start_s=.2, duration_s=.5)
    assert report["estimated_new_jobs"] == 1 and report["estimated_new_frames"] == 5
    assert report["estimated_reusable_jobs"] == report["unknown_jobs"] == 0
    assert report['available_cache_entries']==0 and report['cache_folder']==str(tmp_path/'cache')
    assert report["blend_frames_total"] == 5
    assert project == before


def test_available_key_probe_reads_headers_without_payload_decode_lru_changes_or_eviction(tmp_path, monkeypatch):
    import numpy as np
    import zlib
    from kukkiri.render_cache import ClipCache
    from kukkiri.cache_preflight import available_keys
    cache = ClipCache(tmp_path, max_bytes=2**20)
    pixels = np.random.default_rng(1).integers(0, 256, (2, 8, 8, 3), dtype=np.uint8)
    assert cache.put("a"*64, pixels) and cache.put("b"*64, pixels)
    a, b = cache._path("a"*64), cache._path("b"*64)
    os.utime(a, ns=(10**9, 10**9))
    os.utime(b, ns=(2*10**9, 2*10**9))
    stamps = [p.stat().st_mtime_ns for p in (a, b)]
    before = cache.stats
    def forbidden(*args, **kwargs): pytest.fail("Estimate decoded cache payloads or performed actual cache lookup")
    monkeypatch.setattr(zlib, "decompressobj", forbidden)
    monkeypatch.setattr(ClipCache, "get", forbidden)
    assert available_keys(tmp_path, max_bytes=b.stat().st_size) == {"b"*64}
    assert a.exists() and b.exists()  # Simulated quota eviction only.
    assert [p.stat().st_mtime_ns for p in (a, b)] == stamps
    assert cache.stats == before


@pytest.mark.parametrize('malformed',[False,True])
def test_available_key_probe_rejects_known_invalid_header_metadata(tmp_path,malformed):
    import numpy as np
    from kukkiri.render_cache import ClipCache
    from kukkiri.cache_preflight import available_keys
    cache = ClipCache(tmp_path, max_bytes=2**20)
    assert cache.put("a"*64, np.ones((2, 8, 8, 3), np.uint8))
    path = cache._path("a"*64)
    data = path.read_bytes()
    count = struct.unpack("<I", data[8:12])[0]
    header = json.loads(data[12:12+count])
    header["dtype"] = "uint16"
    if malformed: header=[]
    changed = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(data[:8]+struct.pack("<I", len(changed))+changed+data[12+count:])
    assert available_keys(tmp_path, max_bytes=2**20) == set()


def test_plan_history_merges_variants_deduplicates_and_drops_missing_entries(tmp_path):
    import numpy as np
    from kukkiri.render_cache import ClipCache
    from kukkiri.cache_preflight import PlanHistory, _read
    cache = ClipCache(tmp_path, max_bytes=2**20)
    pixels = np.ones((2, 8, 8, 3), np.uint8)
    assert cache.put("a"*64, pixels) and cache.put("b"*64, pixels)
    profile = {"generated_profile": True}
    first = PlanHistory(tmp_path, profile)
    first.record(canvas(), "primary", "a"*64)
    first.save()
    second = PlanHistory(tmp_path, profile)
    second.record(canvas(84, 110), "primary", "b"*64)
    second.record(canvas(), "primary", "a"*64)
    second.record(canvas(), "primary", None)
    second.save()
    saved = _read(tmp_path, profile)
    assert len(saved["records"]) == 2 and {r["key"] for r in saved["records"]} == {"a"*64, "b"*64}
    cache._path("a"*64).unlink()
    PlanHistory(tmp_path, profile).save()
    assert [r["key"] for r in _read(tmp_path, profile)["records"]] == ["b"*64]


def test_incomplete_or_bounded_history_keeps_unrecorded_geometry_unknown():
    from kukkiri.cache_preflight import estimate_plan
    old,new=spec(),spec(canvas(x=20))
    report=estimate_plan([job(new)],[record(old)],set(),110,history_complete=False)
    assert report['unknown_jobs']==1 and report['estimated_new_jobs']==0


def test_failed_render_history_is_partial_until_a_successful_render(tmp_path):
    import numpy as np
    from kukkiri.cache_preflight import PlanHistory,_read
    from kukkiri.render_cache import ClipCache
    cache=ClipCache(tmp_path,max_bytes=2**20)
    cache.put('a'*64,np.ones((1,2,2,3),np.uint8))
    history=PlanHistory(tmp_path,{'generated':True})
    history.record(canvas(),'primary','a'*64)
    history.save(complete=False)
    assert _read(tmp_path,history.profile)['complete'] is False
    history.save()
    assert _read(tmp_path,history.profile)['complete'] is True
    history.save(complete=False)
    assert _read(tmp_path,history.profile)['complete'] is True


def test_recording_long_history_bounds_memory_and_marks_missing_geometry_uncertain(tmp_path):
    from kukkiri.cache_preflight import PlanHistory,_read
    history=PlanHistory(tmp_path,{'generated':True})
    cc=canvas(0,1)
    for _ in range(2001): history.record(cc,'primary','a'*64)
    assert len(history.records)==2000 and history.limited
    history.save()
    assert _read(tmp_path,history.profile)['limited'] is True


def test_disabled_cache_reports_new_work_without_ltx_parent_uncertainty(tmp_path):
    from kukkiri.cache_preflight import analyze
    from kukkiri import mask_review as masks
    source=tmp_path/'generated-identity.mp4'; source.write_bytes(b'Generated; never decoded')
    project=masks.new_project(source,96,64,30.,110)
    masks.add_region(project,0,[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],0,109)
    report=analyze(project,source,tmp_path,RemasterConfig(ltx=True,render_cache=False,ltx_min_size=0.),
                   cache_root=tmp_path/'cache')
    assert report['estimated_new_jobs']==2 and report['unknown_jobs']==0
    assert report['estimated_new_frames']==110 and report['unknown_frames']==report['estimated_reusable_frames']==0


def test_clearing_render_cache_also_clears_managed_preflight_metadata_only(tmp_path):
    from kukkiri.cache_preflight import PlanHistory,_read
    from kukkiri.render_cache import ClipCache
    history=PlanHistory(tmp_path,{'generated':True}); history.save()
    unrelated=tmp_path/'notes.kplan'; unrelated.write_text('keep')
    assert _read(tmp_path,history.profile)
    assert ClipCache(tmp_path,max_bytes=2**20).clear()==1
    assert not _read(tmp_path,history.profile) and unrelated.read_text()=='keep'


def test_deleting_a_stretch_invalidates_only_nearby_clips_not_everything_after(tmp_path):
    # Batches fill in job order: removing clips used to move every later clip
    # to another batch slot, and slots named cached clips, so every clip to
    # the end of the video looked new.
    import numpy as np
    from kukkiri import cache_preflight as cp, mask_review as masks, mask_objects as objects
    source = tmp_path / "generated-long.mp4"; source.write_bytes(b"generated metadata only")
    n = 1200
    project = masks.new_project(source, 96, 64, 6., n)
    for layer, (name, y) in enumerate((("upper", 4), ("lower", 36))):
        region = objects.create(project, name, 0, n); region.update(object_layer=layer, start=0, end=n - 1)
        for f in range(n):
            m = np.zeros((64, 96), bool); x = 10 + (f // 7) % 40; m[y:y + 20, x:x + 20] = True
            region.setdefault("samples", {})[str(f)] = {"box": [x/96, y/64, (x+20)/96, (y+20)/64], "mask": masks.pack_mask(m)}
    cfg = RemasterConfig(); memo = {}
    def plan(p):
        return cp._plan(p, cp._ShapeFrames(n, (64, 96), 6., 1, lambda: False, None, memo), cfg, 8)
    before = {cp._digest(job["spec"]) for job in plan(project)}
    edited = dict(project, regions=[dict(r) for r in project["regions"]])
    masks.remove_frames(edited, [edited["regions"][0]["id"]], [[400, 700]])
    new = sorted({f for job in plan(edited) if cp._digest(job["spec"]) not in before for f in job["spec"]["frames"]})
    assert new and 300 <= new[0] and new[-1] <= 800
