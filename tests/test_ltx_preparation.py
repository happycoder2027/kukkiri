from types import SimpleNamespace

import pytest
import torch

from kukkiri import cli, detector, device, ltx, remaster, restorer, weights


def test_fast_preparation_builds_an_uncompiled_model(monkeypatch, tmp_path):
    constructed = []
    monkeypatch.setattr(detector, "CensorDetector", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(restorer, "VideoRestorer", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(weights, "detector_checkpoint", lambda p: p / "detector.pth")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CPU)
    monkeypatch.setattr(device, "half_broken", lambda: False)
    monkeypatch.setattr(remaster, "_small_card", lambda: False)
    monkeypatch.setattr(remaster, "_ltx_staged", lambda *a: False)
    monkeypatch.setattr(remaster, "_ltx_resident_blocks", lambda: None)
    monkeypatch.setattr(ltx, "LtxRestorer", lambda *a, **kw: constructed.append(kw) or SimpleNamespace())
    remaster._build_models(tmp_path, remaster.RemasterConfig(ltx=True, ltx_compile=False), .2, 1)
    assert constructed[0]["compile"] is False


def test_model_cache_keeps_compiled_and_fast_start_models_distinct(monkeypatch, tmp_path):
    built = []
    monkeypatch.setenv("KUKKIRI_KEEP_MODELS", "1")
    monkeypatch.setattr(remaster, "_MODEL_CACHE", {})
    monkeypatch.setattr(remaster, "_ltx_staged", lambda *a: False)
    monkeypatch.setattr(remaster, "_build_models", lambda path, cfg, *a: built.append(cfg.ltx_compile) or object())
    compiled = remaster._load_models(tmp_path, remaster.RemasterConfig(ltx=True), .2, 1)
    fast = remaster._load_models(tmp_path, remaster.RemasterConfig(ltx=True, ltx_compile=False), .2, 1)
    assert compiled is not fast and built == [True, False]


def test_cli_sends_fast_preparation_to_backend(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_RAN", [False])
    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    args = SimpleNamespace(model="kiyo-v4", max_1080p=False, sensitivity="normal", keep_fps=False,
                           full_frame=False, codec="h264", threshold=None, ffmpeg="ffmpeg", previews=False,
                           no_ltx_compile=True)
    def restore(*a, config, progress, **kw):
        assert config.ltx_compile is False
        progress(remaster.ProgressEvent(0, "preparing", detail="Loading test weights"))
        return SimpleNamespace(output="output.mp4", frames_touched=1, frames=1, total_s=1)
    cli._run_remaster(restore, tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path, args)
    assert "preparing: Loading test weights" in capsys.readouterr().err


def test_full_picture_loader_enables_tiling_without_changing_automatic_mode(monkeypatch, tmp_path):
    constructed = []
    monkeypatch.setattr(remaster, "_ltx_resident_blocks", lambda: 20)
    monkeypatch.setattr(ltx, "LtxRestorer", lambda *a, **kw: constructed.append(kw) or SimpleNamespace())
    loaded = remaster._load_full_frame(tmp_path)
    assert loaded.tiled_vae is True
    assert constructed[0] == {"compile": False, "resident_blocks": 20}


def test_large_full_picture_uses_valid_spatial_tiles_and_keeps_the_time_axis():
    import pytest
    pytest.importorskip("ltx_core")
    from ltx_core.types import VIDEO_SCALE_FACTORS, VideoPixelShape
    model = object.__new__(ltx.LtxRestorer)
    assert model._vae_tiling(1088, 1920) is None
    model.tiled_vae = True
    assert model._vae_tiling(448, 768) is None
    tiling = model._vae_tiling(1088, 1920)
    tiling.validate(VIDEO_SCALE_FACTORS, VideoPixelShape(batch=1, frames=17, height=1088, width=1920, fps=30))
    split_t, split_h, split_w = tiling.to_splitters(VIDEO_SCALE_FACTORS)
    assert len(split_t(3).intervals) == 1
    assert len(split_h(34).intervals) > 1 and len(split_w(60).intervals) > 1


def test_encoder_dispatches_to_tiled_api_only_when_requested():
    model = object.__new__(ltx.LtxRestorer)
    calls = []
    class Encoder:
        def __call__(self, video):
            calls.append(("plain", video))
            return "plain latent"
        def tiled_encode(self, video, tiling):
            calls.append(("tiled", video, tiling))
            return "tiled latent"
    model.encoder = Encoder()
    assert model._encode_video("synthetic tensors", None) == "plain latent"
    assert model._encode_video("synthetic tensors", "tiling") == "tiled latent"
    assert [c[0] for c in calls] == ["plain", "tiled"]


@pytest.mark.parametrize("latent_frames", [1, 2, 3, 13])
def test_installed_tiled_decoder_accepts_full_picture_frame_ranges(latent_frames):
    pytest.importorskip("ltx_core")
    from ltx_core.model.video_vae.conv_video_decoder import ConvVideoDecoder
    from ltx_core.types import VIDEO_SCALE_FACTORS

    class SyntheticDecoder(ConvVideoDecoder):
        def __init__(self):
            # Exercise the real tile preparation, accumulation and decode
            # methods without constructing weights or running a neural net.
            torch.nn.Module.__init__(self)
            self.video_downscale_factors = VIDEO_SCALE_FACTORS

        def forward(self, latent, timestep=None, generator=None):
            _, _, frames, height, width = latent.shape
            return torch.zeros((1, 3, (frames - 1) * 8 + 1, height * 32, width * 32))

    decoder = SyntheticDecoder()
    model = object.__new__(ltx.LtxRestorer)
    model.tiled_vae = True
    # Small synthetic CPU latents: enough width to require spatial tiling.
    latent = torch.zeros((1, 128, latent_frames, 2, 36))
    tiling = model._vae_tiling(64, 1152)
    tiles = decoder._prepare_tiles(latent, tiling)
    expected_frames = (latent_frames - 1) * 8 + 1
    assert all(tile.out_coords[2].start == 0 and tile.out_coords[2].stop == expected_frames for tile in tiles)
    decoded = torch.cat(list(decoder.decode_video(latent, tiling)))
    assert decoded.shape == (expected_frames, 64, 1152, 3)
    assert torch.allclose(decoded, torch.full_like(decoded, .5))


@pytest.mark.parametrize("frames", [1, 9, 17, 33, 97])
def test_encoder_tile_preparation_preserves_full_picture_and_lead_frame_counts(frames):
    pytest.importorskip("ltx_core")
    from ltx_core.model.video_vae.video_vae import prepare_tiles_for_encoding
    model = object.__new__(ltx.LtxRestorer)
    model.tiled_vae = True
    # A metadata-only tensor exercises real tile geometry without allocating
    # pixel buffers, loading model weights, or reading any media.
    video = torch.empty((1, 3, frames, 1088, 1920), device="meta")
    tiles = prepare_tiles_for_encoding(video, model._vae_tiling(1088, 1920))
    assert len(tiles) > 1
    assert all(tile.in_coords[2] == slice(0, frames) for tile in tiles)
    assert all(tile.out_coords[2] == slice(0, (frames - 1) // 8 + 1) for tile in tiles)
