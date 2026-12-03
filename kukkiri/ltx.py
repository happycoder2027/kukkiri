from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

PREFIX = "model.diffusion_model."
SIGMAS = (1.0, 0.725, 0.0)
FPS = 30.0
SEED = 42
LEAD_STRENGTH = 0.85


def _quantize_rows_eager(rows):
    scale = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
    return (rows.float() / scale).round().clamp(-127,127).to(torch.int8), scale


_ROW_QUANTIZER = None
_ROW_QUANTIZER_FAILED = False
_ROW_DEQUANTIZER = None
_ROW_DEQUANTIZER_FAILED = False


def _quantize_rows(rows):
    global _ROW_QUANTIZER, _ROW_QUANTIZER_FAILED
    if (not rows.is_cuda or _ROW_QUANTIZER_FAILED or torch.compiler.is_compiling()
            or os.environ.get("KUKKIRI_FUSED_INT8", "1") == "0"):
        return _quantize_rows_eager(rows)
    try:
        if _ROW_QUANTIZER is None:
            # Eager division rounding preserves int8 half-integer boundaries.
            _ROW_QUANTIZER = torch.compile(_quantize_rows_eager, fullgraph=True, dynamic=True,
                                          options={"eager_numerics.division_rounding": True})
        return _ROW_QUANTIZER(rows)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _ROW_QUANTIZER_FAILED = True
        logger.warning("Fused int8 row quantization unavailable; using eager operations: %s", error)
        return _quantize_rows_eager(rows)


def _dequantize_rows_eager(product, scale, weight_scale, bias, dtype):
    y = (product.float() * scale * weight_scale).to(dtype)
    return y if bias is None else y + bias


def _dequantize_rows(product, scale, weight_scale, bias, dtype):
    global _ROW_DEQUANTIZER, _ROW_DEQUANTIZER_FAILED
    if (not product.is_cuda or _ROW_DEQUANTIZER_FAILED or torch.compiler.is_compiling()
            or os.environ.get("KUKKIRI_FUSED_INT8", "1") == "0"):
        return _dequantize_rows_eager(product, scale, weight_scale, bias, dtype)
    try:
        if _ROW_DEQUANTIZER is None:
            _ROW_DEQUANTIZER = torch.compile(_dequantize_rows_eager, fullgraph=True, dynamic=True,
                                            options={"emulate_precision_casts": True})
        return _ROW_DEQUANTIZER(product, scale, weight_scale, bias, dtype)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _ROW_DEQUANTIZER_FAILED = True
        logger.warning("Fused int8 rescaling unavailable; using eager operations: %s", error)
        return _dequantize_rows_eager(product, scale, weight_scale, bias, dtype)


class Int8Linear(torch.nn.Module):

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), False) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if rows.shape[0] <= 16:
            y = rows.float() @ (self.weight.float() * self.weight_scale[:, None]).t()
        else:
            q, s = _quantize_rows(rows)
            y = _dequantize_rows(torch._int_mm(q, self.weight.t()), s, self.weight_scale, self.bias, x.dtype)
            return y.reshape(*x.shape[:-1], self.out_features)
        y = y.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


_DTYPES = {"I8": torch.int8, "U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
           "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}


def _header(f) -> tuple[dict, dict, int]:
    n = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(n))
    return header, header.pop("__metadata__", None) or {}, 8 + n


_PIN = []


def _pin_budget() -> int:
    if not _PIN:
        from kukkiri import health

        env = os.environ.get("KUKKIRI_PIN_GB")
        avail, total = health.ram_bytes()
        if env:
            _PIN.append(int(float(env) * 2**30))
        elif os.environ.get("KUKKIRI_LOW_RAM") != "1" or avail is None or total is None:
            _PIN.append(1 << 62)
        else:
            _PIN.append(max(0, min(avail - 8 * 2**30, total // 2)))
        from kukkiri import limits

        cap = limits.ram_pin_budget()
        if cap is not None and not env:
            _PIN[0] = min(_PIN[0], cap)
    return _PIN[0]


class _HostPark:

    RESERVE = 3 * 2**29

    def __init__(self) -> None:
        self.pin, self.bytes, self.reserve = True, 0, None

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        from kukkiri import health

        if not self.pin:
            return t
        if health.pinned["bytes"] + t.nbytes > _pin_budget():
            if os.environ.get("KUKKIRI_LOW_RAM") == "1":
                why = "Low RAM mode"
            elif os.environ.get("KUKKIRI_PIN_GB"):
                why = "KUKKIRI_PIN_GB"
            else:
                why = "RAM limit"
            health.pinned["refused"] = f"{why}: the rest in ordinary RAM"
            return t
        try:
            if self.reserve is None:
                self.reserve = torch.empty(self.RESERVE, dtype=torch.uint8).pin_memory()
            pinned = t.pin_memory()
            self.bytes += t.nbytes
            from kukkiri import health

            health.pinned["bytes"] += t.nbytes
            return pinned
        except RuntimeError as e:
            self.pin = False
            from kukkiri import health

            health.pinned["refused"] = "Windows refused more"
            self.release()
            try:
                torch.zeros(1, device="cuda").add_(1)
            except RuntimeError:
                pass
            logger.warning(f"kiyo-ltx: no more pinned memory after {self.bytes / 2**30:.1f} GB, the rest uses ordinary "
                           f"memory (slower): {str(e).splitlines()[0]}")
            return t

    def release(self) -> None:
        self.reserve = None
        torch._C._host_emptyCache()


def _read_to_device(path: Path, device: torch.device, on_host=lambda name: False) -> dict[str, torch.Tensor]:
    out, park = {}, _HostPark()
    with open(path, "rb") as f:
        header, _, base = _header(f)
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            f.seek(base + a)
            buf = bytearray(f.read(b - a))
            t = torch.frombuffer(buf, dtype=_DTYPES[info["dtype"]]) if b > a else torch.empty(0, dtype=_DTYPES[info["dtype"]])
            t = t.reshape(info["shape"])
            out[name] = park(t) if on_host(name) else t.to(device)
            del buf, t
    park.release()
    return out


def _stream_blocks(blocks: torch.nn.ModuleList, keep: int, device: torch.device) -> None:
    park = _HostPark()
    for block in list(blocks)[keep:]:
        tensors = list(block.parameters()) + list(block.buffers())
        parked = [(t, t.data if t.device.type == "cpu" else park(t.data.to("cpu"))) for t in tensors]
        for t, cpu in parked:
            t.data = cpu

        def load(_mod, _args, parked=parked):
            for t, cpu in parked:
                t.data = cpu.to(device, non_blocking=True)

        def unload(_mod, _args, _out, parked=parked):
            for t, cpu in parked:
                t.data = cpu

        block.register_forward_pre_hook(load)
        block.register_forward_hook(unload)
    park.release()
    torch.cuda.empty_cache()


def _load_transformer(path: Path, device: torch.device, keep: int | None = None) -> torch.nn.Module:
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from ltx_core.model.transformer.model import X0Model

    with open(path, "rb") as f:
        meta = _header(f)[1]
    with torch.device("meta"):
        model = LTXVideoOnlyModelConfigurator.from_metadata({"config": json.loads(meta["config"])})
    def on_host(name: str) -> bool:
        parts = name.removeprefix(PREFIX).split(".")
        return keep is not None and parts[0] == "transformer_blocks" and int(parts[1]) >= keep

    state = {k.removeprefix(PREFIX): v for k, v in _read_to_device(path, device, on_host).items()}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and f"{name}.weight_scale" in state:
            parent, _, child = name.rpartition(".")
            with torch.device("meta"):
                q = Int8Linear(mod.in_features, mod.out_features, mod.bias is not None)
            setattr(model.get_submodule(parent), child, q)
    model.load_state_dict(state, strict=True, assign=True)
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_meta:
            raise RuntimeError("transformer tensor missing from the weights file")
    return X0Model(model).eval()


FP16_ENCODER_FP32_FROM = 5


def _fp32_norms(module: torch.nn.Module) -> None:
    for m in module.modules():
        if "norm" in type(m).__name__.lower():
            m.float()
            m.forward = (lambda f: lambda x, *a, **k: f(x.float(), *a, **k).to(x.dtype))(m.forward)


def _fp16_vae(encoder: torch.nn.Module, decoder: torch.nn.Module) -> None:
    _fp32_norms(encoder)
    _fp32_norms(decoder)
    for i, b in enumerate(encoder.down_blocks):
        if i >= FP16_ENCODER_FP32_FROM:
            b.float()
            if i == FP16_ENCODER_FP32_FROM:
                b.register_forward_pre_hook(lambda m, a: tuple(t.float() if torch.is_tensor(t) else t for t in a))
    for name in ("per_channel_statistics", "conv_norm_out", "conv_act", "conv_out"):
        getattr(encoder, name).float()


def _fp16_attention(module: torch.nn.Module) -> None:

    def half(fn):
        def call(q, k, v, heads, *mask):
            m = tuple(x.half() if torch.is_tensor(x) and x.is_floating_point() else x for x in mask)
            return fn(q.half(), k.half(), v.half(), heads, *m).to(q.dtype)

        return call

    for m in module.modules():
        for name in ("attention_function", "masked_attention_function"):
            if callable(getattr(m, name, None)):
                setattr(m, name, half(getattr(m, name)))


def pad_len(n: int) -> int:
    return 8 * -(-(n - 1) // 8) + 1


class LtxRestorer:
    canvas = 512

    def __init__(self, weights_dir: str | Path, device: str = "cuda", compile: bool = True,
                 resident_blocks: int | None = None) -> None:
        from ltx_core.model.video_vae.memory_efficient_decode import disable_memory_efficient_decode
        from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder

        from kukkiri.weights import ltx_paths

        tr, vae, prompt = ltx_paths(Path(weights_dir))
        from kukkiri import health

        health.pinned.update(bytes=0, refused="")
        self.weights_dir, self.compiled, self.resident_blocks = weights_dir, compile, resident_blocks
        self.device, self.dtype = torch.device(device), torch.bfloat16
        older = torch.cuda.get_device_capability(self.device)[0] < 8
        self.vae_dtype = torch.float16 if older else self.dtype
        self.context = load_file(str(prompt))["video_encoding"].to(self.device, self.dtype)
        try:
            self.model = _load_transformer(tr, self.device, resident_blocks)
        except MemoryError as e:
            raise MemoryError("kiyo-ltx ran out of system memory: on this GPU it keeps part of the model in RAM (up to about "
                              "12 GB). Close other programs, or use kiyo-v4") from e
        self.encoder = ImageConditioner(str(vae), self.vae_dtype, self.device)._encoder_builder.build(
            device=self.device, dtype=self.vae_dtype
        ).eval()
        dec = VideoDecoder(str(vae), self.vae_dtype, self.device)._prepared_builder().build(
            device=self.device, dtype=self.vae_dtype
        )
        self.decoder = disable_memory_efficient_decode(dec.eval())
        if older:
            _fp16_attention(self.model)
            _fp16_vae(self.encoder, self.decoder)
        if compile:
            from ltx_core.model.transformer.compiling import CompilationConfig, compile_transformer

            compile_transformer(self.model.velocity_model, CompilationConfig())
            self.encoder = torch.compile(self.encoder)
            self.decoder.forward = torch.compile(self.decoder.forward)
        if resident_blocks is not None and resident_blocks < len(self.model.velocity_model.transformer_blocks):
            _stream_blocks(self.model.velocity_model.transformer_blocks, resident_blocks, self.device)

    def warm(self, n_frames: int) -> None:
        self._warming = True
        try:
            self._warm_clips(n_frames)
            failed = None
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            if not self.compiled:
                raise
            failed = f"{type(e).__name__}: {str(e).strip()[:1500]}"
        if failed is not None:
            import logging

            logging.getLogger(__name__).warning(f"kiyo-ltx: compiling failed, continuing uncompiled (slower): {failed}")
            torch._dynamo.reset()
            for k in ("model", "encoder", "decoder", "context"):
                setattr(self, k, None)
            gc.collect()
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()
            self.__init__(self.weights_dir, str(self.device), compile=False, resident_blocks=self.resident_blocks)
            self._warming = True
            self._warm_clips(n_frames)
        torch.cuda.synchronize()
        self._warming = False

    def _warm_clips(self, n_frames: int) -> None:
        from kukkiri.geometry import LEAD

        blank = np.zeros((n_frames, self.canvas, self.canvas, 3), np.uint8)
        self.restore_canvas(blank)
        self.restore_canvas(blank, blank[:LEAD])

    def restore_clip(self, tr, sp, cc, lead=None) -> np.ndarray:
        return self.restore_canvas(cc.crops, lead)

    def _stage(self, name: str) -> None:
        callback = getattr(self, "on_stage", None)
        if callback is not None:
            callback(name)

    def _vae_tiling(self, height: int, width: int):
        if not getattr(self, "tiled_vae", False) or max(height, width) <= 1024:
            return None
        from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig

        # Bound VAE activations spatially; the full latent still goes through
        # the transformer, so resolution and global attention are preserved.
        spatial = DimensionSizeConfig(tile_size=512, overlap=128)
        # LTX 1.6.2's decoder requires a finite temporal output slice, even
        # when only spatial tiling is needed. An explicit 128-frame window
        # enables its temporal mapper and covers our <=97 padded frames
        # without splitting time. Overlap also satisfies the encoder API.
        temporal = DimensionSizeConfig(tile_size=128, overlap=16)
        return TileSizeConfig(frames=temporal, height=spatial, width=spatial)

    def _encode_video(self, video, tiling):
        return self.encoder(video) if tiling is None else self.encoder.tiled_encode(video, tiling)

    @torch.inference_mode()
    def restore_canvas(self, crops, lead=None) -> np.ndarray:
        from kukkiri import limits

        token = None if getattr(self, "_warming", False) else limits.begin()
        try:
            return self._restore_canvas(crops, lead)
        finally:
            limits.end(token)

    def _restore_canvas(self, crops, lead=None) -> np.ndarray:
        from ltx_core.components.diffusion_steps import EulerDiffusionStep
        from ltx_core.components.noisers import GaussianNoiser
        from ltx_core.components.patchifiers import VideoLatentPatchifier
        from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core.tools import VideoLatentTools
        from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape, VideoPixelShape
        from ltx_pipelines.utils.blocks.diffusion_stage import _build_state
        from ltx_pipelines.utils.denoisers import SimpleDenoiser
        from ltx_pipelines.utils.helpers import create_initial_video_latent
        from ltx_pipelines.utils.samplers import _step_state
        from ltx_pipelines.utils.types import ModalitySpec

        import time

        from kukkiri import health

        t0 = time.time()
        x = crops if isinstance(crops, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(crops))
        x = x.to(self.device).flip(-1)
        n, h, w = x.shape[:3]
        tiling = self._vae_tiling(h, w)
        m = pad_len(n)
        if m > n:
            x = torch.cat([x, x[-1:].expand(m - n, -1, -1, -1)])
        video = (x.permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
        self._stage("Encoding whole-picture frames")
        ref = self._encode_video(video, tiling).to(self.dtype)
        conds = [VideoConditionByReferenceLatent(ref)]
        if lead is not None:
            y = lead if isinstance(lead, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(lead))
            y = (y.to(self.device).flip(-1).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
            conds.insert(0, VideoConditionByLatentIndex(self._encode_video(y, tiling).to(self.dtype), LEAD_STRENGTH, 0))
        if self.resident_blocks is not None:
            del video, x
            torch.cuda.empty_cache()
        sf = SpatioTemporalScaleFactors.default()
        latent = create_initial_video_latent(
            pixel_shape=VideoPixelShape(batch=1, frames=m, height=h, width=w, fps=FPS),
            device=self.device,
            dtype=self.dtype,
            scale_factors=sf,
        )
        spec = ModalitySpec(
            latent=latent, conditioning_fps=FPS, context=self.context, conditionings=conds
        )
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(latent.shape), FPS, scale_factors=sf
        )
        g = torch.Generator(device=self.device).manual_seed(SEED)
        state = _build_state(spec, tools, GaussianNoiser(generator=g), self.dtype, self.device)
        sigmas = torch.tensor(SIGMAS)
        for i in range(len(SIGMAS) - 1):
            self._stage(f"LTX denoising step {i + 1} of {len(SIGMAS) - 1}")
            res, _ = SimpleDenoiser()(self.model, state, None, sigmas.to(self.device), i, self.context, None)
            state = _step_state(state, res.denoised, EulerDiffusionStep(), sigmas, i)
        out = tools.unpatchify(tools.clear_conditioning(state)).latent
        if self.resident_blocks is not None:
            del state, res, spec
            torch.cuda.empty_cache()
        self._stage("Decoding restored whole-picture frames")
        frames = torch.cat(list(self.decoder.decode_video(out.to(self.vae_dtype), tiling, g)))
        out = (frames[:n].float().clamp(0, 1) * 255 + 0.5).to(torch.uint8).flip(-1).cpu().numpy()
        if self.resident_blocks is not None:
            del frames
            torch.cuda.empty_cache()
        if not getattr(self, "_warming", False):
            health.ltx_seconds.append(time.time() - t0)
        return out
