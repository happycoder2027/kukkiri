"""Temporal blending tests use generated pixels only; no input media paths."""
import numpy as np
import pytest
import torch
import cv2
import os

from kukkiri.temporal import TemporalStabilizer
from kukkiri import streaming, remaster, cli, split
from kukkiri.tracker import Track


def guide(value=30, hw=(96,128)):
    return np.full((*hw,3), value, np.uint8)


def crop(value=100, hw=(40,40)):
    return torch.full((3,*hw), float(value))


def test_off_is_exact_identity_without_motion_history(monkeypatch):
    monkeypatch.setattr(cv2, "DISOpticalFlow_create", lambda *a: pytest.fail("off must not run optical flow"))
    t = TemporalStabilizer(0)
    x = crop()
    t.begin_frame(0, guide())
    assert t.apply(0,x,torch.ones((1,40,40)),(20,20,60,60)) is x
    assert not t.history and t.gray is None


def test_weight_blends_previous_stabilized_output_not_unrestored_pixels():
    t = TemporalStabilizer(.6)
    rect, alpha = (20,20,60,60), torch.ones((1,40,40))
    t.begin_frame(0,guide(30))
    torch.testing.assert_close(t.apply(1,crop(100),alpha,rect),crop(100))
    t.begin_frame(1,guide(30))
    torch.testing.assert_close(t.apply(1,crop(200),alpha,rect),crop(140))
    t.begin_frame(2,guide(30))
    torch.testing.assert_close(t.apply(1,crop(100),alpha,rect),crop(124))


def test_changing_rects_new_coverage_and_erasures_do_not_reuse_wrong_pixels():
    t = TemporalStabilizer(.6)
    old_alpha = torch.ones((1,40,40))
    old_alpha[:,:,20:25] = 0
    t.begin_frame(0,guide())
    t.apply(1,crop(100),old_alpha,(20,20,60,60))
    current_alpha = torch.ones((1,40,40))
    current_alpha[:,:10] = 0
    t.begin_frame(1,guide())
    result = t.apply(1,crop(200),current_alpha,(30,20,70,60))
    assert (result[:,:10] == 200).all()  # Current exclusion.
    assert (result[:,10:,10:15] == 200).all()  # Previous exclusion in global coordinates.
    assert (result[:,:,30:] == 200).all()  # Newly exposed strip.
    torch.testing.assert_close(result[:,10:,:10], torch.full_like(result[:,10:,:10],140))


def test_scene_cuts_frame_gaps_track_ids_and_shapes_reset_history():
    t = TemporalStabilizer(.6)
    alpha, rect = torch.ones((1,40,40)), (20,20,60,60)
    t.begin_frame(0,guide(20))
    t.apply(1,crop(100),alpha,rect)
    t.begin_frame(1,guide(240))
    torch.testing.assert_close(t.apply(1,crop(200),alpha,rect),crop(200))
    assert t.stats["scene_resets"] == 1
    t.begin_frame(2,guide(240))
    torch.testing.assert_close(t.apply(2,crop(100),alpha,rect),crop(100))
    t.begin_frame(4,guide(240))
    torch.testing.assert_close(t.apply(2,crop(200),alpha,rect),crop(200))
    t.begin_frame(5,guide(240,(100,140)))
    torch.testing.assert_close(t.apply(2,crop(100),alpha,rect),crop(100))


def test_local_disappearance_rejects_old_restoration():
    rng = np.random.default_rng(7)
    a = guide(20)
    a[20:60,20:60] = rng.integers(150,230,(40,40,3),dtype=np.uint8)
    b = a.copy()
    b[20:60,20:60] = 20
    t = TemporalStabilizer(.9)
    alpha, rect = torch.ones((1,40,40)), (20,20,60,60)
    t.begin_frame(0,a)
    t.apply(1,crop(220),alpha,rect)
    t.begin_frame(1,b)
    result = t.apply(1,crop(40),alpha,rect)
    assert float(result[:,10:30,10:30].max()) < 45


@pytest.mark.parametrize("budget",[640*640,640*360])
def test_square_guide_keeps_motion_alignment_while_bounding_work(budget):
    import cv2
    rng=np.random.default_rng(881)
    texture=cv2.resize(rng.integers(60,190,(8,8,3),dtype=np.uint8),(80,80),interpolation=cv2.INTER_LINEAR).astype(np.float32)
    t=TemporalStabilizer(.6,max_guide_pixels=budget)
    errors=[]
    for fi in range(8):
        frame=np.full((1080,1080,3),30,np.uint8)
        x=200+fi*6
        frame[300:380,x:x+80]=texture.astype(np.uint8)
        t.begin_frame(fi,frame)
        current=torch.from_numpy(texture+(20 if fi%2 else -20)).permute(2,0,1)
        out=t.apply(1,current,torch.ones((1,80,80)),(x,300,x+80,380))
        if fi>=3: errors.append(float((out.permute(1,2,0)[15:-15,15:-15]-torch.from_numpy(texture)[15:-15,15:-15]).abs().mean()))
    assert np.mean(errors)<15
    assert t.gray.size<=budget
    if budget==640*360: assert t.gray.shape==(480,480)
    assert t.stats["flow_s"]>0


def test_history_memory_is_bounded_and_completed_tracks_can_be_released():
    t = TemporalStabilizer(.6, max_history_bytes=40*40*4*4)
    t.begin_frame(0,guide())
    for key in range(10):
        t.apply(key,crop(),torch.ones((1,40,40)),(20,20,60,60))
    assert len(t.history) == 1 and t.history_bytes <= t.max_history_bytes
    assert t.stats["history_drops"] == 9
    t.forget(9)
    assert not t.history and t.history_bytes == 0


def test_generated_moving_texture_is_aligned_before_blending():
    rng = np.random.default_rng(18)
    base = cv2.resize(rng.integers(40,200,(24,32,3),dtype=np.uint8),(192,128),interpolation=cv2.INTER_NEAREST)
    t = TemporalStabilizer(.6)
    alpha, rect = torch.ones((1,128,192)), (0,0,192,128)
    raw_errors, smooth_errors = [], []
    for fi in range(20):
        affine = np.float32([[1,0,fi*2],[0,1,fi]])
        truth = cv2.warpAffine(base,affine,(192,128),borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        t.begin_frame(fi,truth.astype(np.uint8))
        current = torch.from_numpy(truth.copy()).permute(2,0,1) + (18 if fi%2 else -18)
        result = t.apply(1,current,alpha,rect).permute(1,2,0).numpy()
        if fi >= 5:
            raw_errors.append(np.abs(current.permute(1,2,0).numpy()[24:-24,24:-24]-truth[24:-24,24:-24]).mean())
            smooth_errors.append(np.abs(result[24:-24,24:-24]-truth[24:-24,24:-24]).mean())
    assert np.mean(smooth_errors) < .5*np.mean(raw_errors)


@pytest.mark.parametrize("as_tensor", [False,True])
def test_actual_mask_blend_is_smoother_and_preserves_background(as_tensor):
    t = TemporalStabilizer(.6)
    track = Track(0)
    mask = np.zeros((96,128),bool)
    mask[20:60,20:60] = True
    track.boxes = {fi:(20,20,60,60) for fi in range(16)}
    track.masks = {fi:mask for fi in range(16)}
    values=[]
    for fi in range(16):
        frame = torch.from_numpy(guide()) if as_tensor else guide()
        acc={(0,fi):(crop(100+20*(1 if fi%2 else -1)),1.,(20,20,60,60))}
        assert streaming._blend_frame_gpu(fi,[track],acc,frame,(96,128),t)
        assert (frame[0,0] == 30).all()
        values.append(float(frame[40,40,0]))
    assert np.abs(np.diff(values[5:])).mean() < 15  # Original flicker is 40 levels.
    assert not t.history  # Completed track does not hold GPU history.


@pytest.mark.parametrize("value", [-.1, .91, float("nan"), float("inf"), True, "0.5"])
def test_invalid_config(value):
    with pytest.raises(ValueError,match="temporal_smoothing"):
        remaster.RemasterConfig(temporal_smoothing=value)


@pytest.mark.parametrize("value", ["-.1", ".91", "nan", "inf", "bad"])
def test_cli_rejects_bad_strength_before_opening_media(value):
    with pytest.raises(SystemExit) as e:
        cli.main(["restore","not-opened.mp4","--temporal-smoothing",value])
    assert e.value.code == 2


def test_smoothing_is_part_of_split_resume_identity(tmp_path):
    source=tmp_path/"generated-identity.mp4"
    source.write_bytes(b"generated metadata only")
    a=split._identity(source,remaster.RemasterConfig(),None,tmp_path)
    b=split._identity(source,remaster.RemasterConfig(temporal_smoothing=.6),None,tmp_path)
    assert a != b and b["config"]["temporal_smoothing"] == .6
    assert "temporal_smoothing" not in a["config"]


@pytest.mark.skipif(os.environ.get("KUKKIRI_TEST_CUDA") != "1", reason="explicit CUDA test")
def test_cuda_matches_cpu_and_releases_history():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cpu, gpu = TemporalStabilizer(.6), TemporalStabilizer(.6)
    rect=(20,20,60,60)
    alpha=torch.ones((1,40,40))
    alpha[:,:,20:25]=0
    for fi in range(5):
        frame=torch.from_numpy(guide())
        cpu.begin_frame(fi,frame)
        gpu.begin_frame(fi,frame.cuda())
        current=crop(100+fi*10)
        a=cpu.apply(1,current,alpha,rect)
        b=gpu.apply(1,current.cuda(),alpha.cuda(),rect)
        torch.testing.assert_close(a,b.cpu(),rtol=0,atol=1e-3)
    gpu.clear()
    assert not gpu.history and gpu.history_bytes == 0 and not gpu.fields


@pytest.mark.parametrize("error", [torch.OutOfMemoryError("generated OOM"), cv2.error("generated flow failure")])
def test_optional_postprocess_failure_falls_back_without_losing_restoration(monkeypatch, caplog, error):
    t = TemporalStabilizer(.6)
    alpha, rect = torch.ones((1,40,40)), (20,20,60,60)
    t.begin_frame(0,guide())
    t.apply(1,crop(100),alpha,rect)
    t.begin_frame(1,guide())
    def fail(*args): raise error
    monkeypatch.setattr(t,"_field",fail)
    current = crop(200)
    assert t.apply(1,current,alpha,rect) is current
    assert not t.history and t.strength == 0
    assert "continuing with current restorations" in caplog.text


def test_tiny_generated_frames_do_not_abort_restoration():
    t = TemporalStabilizer(.6)
    for fi in range(3):
        t.begin_frame(fi,guide(30,(10,14)))
        result=t.apply(1,crop(100,(10,14)),torch.ones((1,10,14)),(0,0,14,10))
        torch.testing.assert_close(result,crop(100,(10,14)))
