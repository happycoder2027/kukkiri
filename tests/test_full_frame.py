
import pytest

torch = pytest.importorskip("torch")

from kukkiri import cli, full_frame


class _Frames:
    def __init__(self, n, hw, batch=32):
        self.f = [torch.full((*hw, 3), i % 200, dtype=torch.uint8) for i in range(n)]
        self.batch, self.released = batch, []

    def iter_batches(self):
        for i in range(0, len(self.f), self.batch):
            yield self.f[i : i + self.batch]

    def release(self, i):
        self.released.append(i)


class _Ltx:

    def __init__(self):
        self.shapes = []

    def restore_canvas(self, x, lead=None):
        self.shapes.append(tuple(x.shape))
        return x.numpy()


@pytest.mark.parametrize("n", [1, 12, 13, 95, 96, 97, 108, 109, 180, 181, 300])
def test_every_frame_once_in_order_and_unchanged(n):
    frames, ltx, out = _Frames(n, (30, 50)), _Ltx(), []
    assert full_frame.restore(frames, ltx, lambda i, f: out.append((i, f))) == n
    assert [i for i, _ in out] == list(range(n)) == frames.released
    for i, f in out:
        assert torch.equal(f, frames.f[i])
    assert all(t <= 96 and (h, w) == (32, 64) for t, h, w, _ in ltx.shapes)


def test_too_little_gpu_memory_says_so():
    class Full:
        def restore_canvas(self, x, lead=None):
            raise torch.OutOfMemoryError("x")

    with pytest.raises(MemoryError, match="50x30"):
        full_frame.restore(_Frames(3, (30, 50)), Full(), lambda i, f: None)


@pytest.mark.parametrize("extra", [["--model", "kiyo-v4"], ["--model", "kiyo-ltx-v1", "--vr", "sbs"]])
def test_needs_kiyo_ltx_and_no_vr(monkeypatch, capsys, tmp_path, extra):
    monkeypatch.setattr(cli, "_gpu_problem", lambda: None)
    monkeypatch.setattr(cli, "pick", lambda: cli.Device.CUDA)
    import types

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=96 * 2**30))
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        cli.main(["restore", str(tmp_path / "a.mp4"), "--full-frame", *extra])
    assert e.value.code == 1 and "--full-frame needs" in capsys.readouterr().err


@pytest.mark.parametrize("hw,expected", [((432, 768), 96), ((720, 1280), 33), ((1080, 1920), 17),
                                         ((1920, 1080), 17), ((2160, 3840), 17)])
def test_resolution_bounds_the_full_picture_window(hw, expected):
    assert full_frame.clip_length(hw) == expected


@pytest.mark.parametrize("clip_size", [17, 25, 33])
@pytest.mark.parametrize("n", [1, 12, 13, 17, 18, 25, 33, 34, 73, 120, 181])
def test_short_windows_keep_every_frame_and_blend_seams(monkeypatch, clip_size, n):
    # Synthetic CPU tensors only: exercise all overlap and final-tail boundaries.
    monkeypatch.setattr(full_frame, "clip_length", lambda hw: clip_size)
    frames, ltx, out, calls = _Frames(n, (10, 14), batch=16), _Ltx(), [], []
    def on_clip(start, count):
        # Notification must happen before the potentially expensive model call.
        assert len(calls) == len(ltx.shapes)
        calls.append((start, count))
    assert full_frame.restore(frames, ltx, lambda i, f: out.append((i, f.clone())), on_clip=on_clip) == n
    assert [i for i, _ in out] == list(range(n)) == frames.released
    assert all(torch.equal(f, frames.f[i]) for i, f in out)
    assert len(calls) == len(ltx.shapes) and all(count <= clip_size for _, count in calls)


def test_full_picture_notifies_before_an_inference_failure():
    calls = []
    class Full:
        def restore_canvas(self, x, lead=None):
            assert calls == [(0, 3)]
            raise torch.OutOfMemoryError("synthetic failure")
    with pytest.raises(MemoryError):
        full_frame.restore(_Frames(3, (10, 14)), Full(), lambda *a: None,
                            on_clip=lambda start, count: calls.append((start, count)))


def test_whole_picture_temporal_smoothing_uses_same_ordered_output_path():
    import numpy as np
    class Flicker:
        def restore_canvas(self,x,lead=None):
            output=np.empty(x.shape,np.uint8)
            for i in range(len(output)):
                output[i]=80 if i%2==0 else 120
            return output
    frames = _Frames(20,(64,96))
    frames.f = [torch.full((64,96,3),30,dtype=torch.uint8) for _ in range(20)]
    output=[]
    assert full_frame.restore(frames,Flicker(),lambda fi,f: output.append((fi,f.clone())),temporal_smoothing=.6) == 20
    assert [fi for fi,_ in output] == list(range(20)) == frames.released
    values=[float(f[30,40,0]) for _,f in output]
    assert np.abs(np.diff(values[5:])).mean() < 15
