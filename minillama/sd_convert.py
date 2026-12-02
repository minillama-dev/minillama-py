"""Streaming PC-side Stable Diffusion checkpoint converter for fast phone transfers.

Converts `.safetensors` checkpoints (SD 1.0 / SD 1.5 / Illustrious / SDXL) on the PC
with minimal peak RAM (< 100 MB) into compact mobile-ready formats natively loaded by
MiniLlama's on-device engine (`stable-diffusion.cpp` / `ggml-vulkan`):

  - `fp8`  : OCP FP8 E4M3FN `.safetensors` (~50% smaller, standard format)
  - `q8_0` : GGML Q8_0 `.gguf` v3 (~50% smaller, zero phone load-time conversion,
             native Vulkan `dp4a` 8-bit acceleration)
  - `fp4`  : GGML Q4_0 `.gguf` v3 (~70% smaller, zero phone load-time conversion,
             native Vulkan `dp4a` 4-bit acceleration)

Sensitive tensors (VAE / `first_stage_model`, biases, norms, embeddings, timestep
conditioners, input/output convs, and tensors whose innermost dim is not divisible by 32
for block-quantized GGUF) are automatically kept in crisp FP16/FP32.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import config

VALID_FORMATS = ("orig", "fp8", "q8_0", "fp4")

# ggml_type enum values from ggml.h
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_BF16 = 30

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

_CONVERT_LOCKS_GUARD = threading.Lock()
_CONVERT_LOCKS: dict[str, threading.Lock] = {}

_BLOCK_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
_BLOCK_Q4_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])

_LUT_LOCK = threading.Lock()
_FP16_TO_FP8_LUT: np.ndarray | None = None
_BF16_TO_FP8_LUT: np.ndarray | None = None

_PROTECTED_SUBSTRINGS = (
    "first_stage_model.",
    "vae.",
    "time_embed.",
    "label_emb.",
    "embedding",
    "pos_embed",
    "input_blocks.0.0.",
    "out.2.",
    "conv_in.",
    "conv_out.",
    "img_in.",
    "txt_in.",
    "time_in.",
    "vector_in.",
    "guidance_in.",
    "final_layer.",
    "x_embedder.",
    "t_embedder.",
    "y_embedder.",
    "context_embedder.",
    "scale_shift_table",
)

_PROTECTED_SUFFIXES = (
    ".bias",
    ".scale",
    ".weight_scale",
    ".weight_codebook",
    ".weight_s_channel",
    ".weight_s_rel",
    "_pad_token",
)


def normalize_format(fmt: str | None) -> str:
    val = (fmt or "orig").strip().lower()
    if val in ("", "orig", "original", "none"):
        return "orig"
    if val in ("fp8", "f8", "f8_e4m3", "fp8_e4m3"):
        return "fp8"
    if val in ("q8", "q8_0", "int8", "8bit"):
        return "q8_0"
    if val in ("fp4", "q4", "q4_0", "int4", "4bit"):
        return "fp4"
    return "orig"


def output_filename_for(src_name: str, fmt: str) -> str:
    norm = normalize_format(fmt)
    if norm == "orig" or not src_name.lower().endswith(".safetensors"):
        return src_name
    stem = src_name[: -len(".safetensors")]
    if norm == "fp8":
        return f"{stem}_fp8.safetensors"
    if norm == "q8_0":
        return f"{stem}_q8_0.gguf"
    if norm == "fp4":
        return f"{stem}_q4_0.gguf"
    return src_name


def estimate_converted_bytes(src_bytes: int, fmt: str) -> int:
    norm = normalize_format(fmt)
    if src_bytes <= 0 or norm == "orig":
        return src_bytes
    if norm == "fp8":
        return max(1, int(src_bytes * 0.54))
    if norm == "q8_0":
        return max(1, int(src_bytes * 0.56))
    if norm == "fp4":
        return max(1, int(src_bytes * 0.36))
    return src_bytes


def should_quantize_tensor(name: str, shape: list[int], dtype: str, fmt: str) -> bool:
    """Return True if tensor should be quantized to `fmt` (`fp8`, `q8_0`, or `fp4`)."""
    if dtype not in ("F16", "BF16", "F32", "F64", "F8_E4M3"):
        return False
    if len(shape) < 2:
        return False
    numel = 1
    for d in shape:
        if d <= 0:
            return False
        numel *= d
    min_elems = 16384 if fmt == "fp4" else 4096
    if numel < min_elems:
        return False

    low = name.lower()
    if any(low.endswith(suf) for suf in _PROTECTED_SUFFIXES):
        return False
    if any(tok in low for tok in _PROTECTED_SUBSTRINGS):
        return False
    if "norm" in low and len(shape) <= 2 and min(shape) <= 4:
        return False

    if fmt in ("q8_0", "fp4"):
        # In GGUF, ne[0] is the innermost (last PyTorch) dimension and must be a multiple of 32.
        # This naturally keeps 3x3 / 1x1 4D conv kernels in crisp FP16 while quantizing all
        # heavy 2D linear / attention / MLP weights (the majority of SDXL & CLIP weights).
        if shape[-1] % 32 != 0:
            return False
    return True


def f32_to_fp8_e4m3(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to OCP FP8 E4M3FN (`uint8`), round-to-nearest-even, finite-clamped."""
    x = np.asarray(arr, dtype=np.float32)
    flat = x.reshape(-1)
    bits = flat.view(np.uint32)
    sign = ((bits >> np.uint32(31)) << np.uint32(7)).astype(np.uint8)

    ax = np.abs(flat)
    ax = np.nan_to_num(ax, nan=0.0, posinf=448.0, neginf=0.0)
    ax = np.minimum(ax, np.float32(448.0))

    out = np.empty(flat.shape, dtype=np.uint8)

    # Subnormal / zero region: ax < 2^-6 = 0.015625
    sub_mask = ax < np.float32(2.0**-6)
    if np.any(sub_mask):
        q = np.rint(ax[sub_mask] * np.float32(512.0)).astype(np.uint8)
        # q == 8 rounds cleanly into smallest normal (exp=1, mant=0 -> 0x08)
        out[sub_mask] = q

    norm_mask = ~sub_mask
    if np.any(norm_mask):
        ab = ax[norm_mask].view(np.uint32)
        f32_exp = ((ab >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
        f32_mant = ab & np.uint32(0x7FFFFF)
        # Round-to-nearest-even from 23 bits -> 3 bits
        lsb = (f32_mant >> np.uint32(20)) & np.uint32(1)
        rounded = f32_mant + np.uint32(0x7FFFF) + lsb
        mant3 = (rounded >> np.uint32(20)).astype(np.int32)
        e4 = f32_exp - 120  # (f32_exp - 127) + 7

        carry = mant3 >= 8
        if np.any(carry):
            mant3 = np.where(carry, 0, mant3)
            e4 = np.where(carry, e4 + 1, e4)

        # Clamp at max finite E4M3FN (exp=15, mant=6 -> 448.0; exp=15, mant=7 is NaN)
        overflow = (e4 > 15) | ((e4 == 15) & (mant3 >= 7))
        if np.any(overflow):
            e4 = np.where(overflow, 15, e4)
            mant3 = np.where(overflow, 6, mant3)

        out[norm_mask] = ((e4 << 3) | mant3).astype(np.uint8)

    result = (sign | out).reshape(x.shape)
    return result


def _get_fp16_to_fp8_lut() -> np.ndarray:
    global _FP16_TO_FP8_LUT
    lut = _FP16_TO_FP8_LUT
    if lut is not None:
        return lut
    with _LUT_LOCK:
        if _FP16_TO_FP8_LUT is None:
            all_u16 = np.arange(65536, dtype="<u2")
            all_f32 = all_u16.view("<f2").astype(np.float32)
            _FP16_TO_FP8_LUT = np.ascontiguousarray(f32_to_fp8_e4m3(all_f32), dtype=np.uint8)
        return _FP16_TO_FP8_LUT


def _get_bf16_to_fp8_lut() -> np.ndarray:
    global _BF16_TO_FP8_LUT
    lut = _BF16_TO_FP8_LUT
    if lut is not None:
        return lut
    with _LUT_LOCK:
        if _BF16_TO_FP8_LUT is None:
            all_u16 = np.arange(65536, dtype="<u2")
            all_f32 = (all_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            _BF16_TO_FP8_LUT = np.ascontiguousarray(f32_to_fp8_e4m3(all_f32), dtype=np.uint8)
        return _BF16_TO_FP8_LUT


def raw_to_fp8_e4m3_bytes(raw_bytes: bytes, in_dtype: str) -> bytes:
    """Fast streaming conversion of raw safetensors tensor bytes to FP8 E4M3FN bytes."""
    if in_dtype == "F8_E4M3":
        return raw_bytes
    if in_dtype == "F16":
        lut = _get_fp16_to_fp8_lut()
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        return lut[u16].tobytes()
    if in_dtype == "BF16":
        lut = _get_bf16_to_fp8_lut()
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        return lut[u16].tobytes()
    arr_f32 = _decode_tensor_to_f32(raw_bytes, in_dtype)
    return f32_to_fp8_e4m3(arr_f32).tobytes()


def fp8_e4m3_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3FN (`uint8`) array back to `float32`."""
    raw = np.asarray(u8, dtype=np.uint8)
    sign = np.where((raw & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((raw >> 3) & 0x0F).astype(np.int32)
    mant = (raw & 0x07).astype(np.float32)
    is_nan = (exp == 15) & (mant == 7)
    val = np.where(
        exp == 0,
        mant * np.float32(2.0**-9),
        (np.float32(1.0) + mant * np.float32(0.125)) * np.ldexp(np.float32(1.0), exp - 7),
    )
    val = np.where(is_nan, np.float32(0.0), val)
    return (sign * val).astype(np.float32)


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Encode float32 array into GGML `block_q8_0` bytes (34 bytes per 32 elements)."""
    flat = np.asarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    blocks = np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / np.float32(127.0)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)

    packed = np.empty(blocks.shape[0], dtype=_BLOCK_Q8_0_DTYPE)
    packed["d"] = d.astype("<f2")
    packed["qs"] = qs
    return packed.tobytes()


def quantize_q4_0(arr_f32: np.ndarray) -> bytes:
    """Encode float32 array into GGML `block_q4_0` bytes (18 bytes per 32 elements)."""
    flat = np.asarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q4_0 requires element count divisible by 32, got {flat.size}")
    blocks = np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, 32)
    n_blocks = blocks.shape[0]
    idx = np.argmax(np.abs(blocks), axis=1)
    signed_max = blocks[np.arange(n_blocks), idx]
    d = signed_max / np.float32(-8.0)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0.0)

    # Matches ggml-quants.c:quantize_row_q4_0_ref:
    #   xi0 = min(15, (uint8_t)(v0 * id + 8.5f))
    #   qs[j] = xi0 | (xi1 << 4)  for j in 0..15
    q = np.clip(np.floor(blocks * inv_d[:, None] + np.float32(8.5)), 0, 15).astype(np.uint8)
    qs = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)

    packed = np.empty(n_blocks, dtype=_BLOCK_Q4_0_DTYPE)
    packed["d"] = d.astype("<f2")
    packed["qs"] = qs
    return packed.tobytes()


def _read_safetensors_header(fp) -> tuple[dict[str, Any], int]:
    hdr_len_bytes = fp.read(8)
    if len(hdr_len_bytes) != 8:
        raise ValueError("Invalid safetensors file: truncated header length")
    (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
    if hdr_len <= 0 or hdr_len > 256 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length: {hdr_len}")
    raw_hdr = fp.read(hdr_len)
    if len(raw_hdr) != hdr_len:
        raise ValueError("Invalid safetensors file: truncated JSON header")
    header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header JSON")
    return header, 8 + hdr_len


def _decode_tensor_to_f32(raw_bytes: bytes, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype="<f2").astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype == "F64":
        return np.frombuffer(raw_bytes, dtype="<f8").astype(np.float32)
    if dtype == "F8_E4M3":
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        return fp8_e4m3_to_f32(u8)
    raise ValueError(f"Unsupported floating dtype for conversion: {dtype}")


def _convert_to_fp8_safetensors(src_path: Path, dst_path: Path) -> None:
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    try:
        with src_path.open("rb") as src:
            in_header, data_start = _read_safetensors_header(src)

            out_header: dict[str, Any] = {}
            in_meta = in_header.get("__metadata__")
            meta_copy = dict(in_meta) if isinstance(in_meta, dict) else {}
            meta_copy["minillama_format"] = "fp8_e4m3"
            out_header["__metadata__"] = meta_copy

            plan: list[tuple[str, str, list[int], int, int, str]] = []
            out_cursor = 0
            for name, info in in_header.items():
                if name == "__metadata__":
                    continue
                dtype = str(info["dtype"])
                shape = [int(d) for d in info["shape"]]
                begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                numel = 1
                for d in shape:
                    numel *= d

                if should_quantize_tensor(name, shape, dtype, "fp8"):
                    out_dtype = "F8_E4M3"
                    out_nbytes = numel
                elif dtype in ("F32", "BF16", "F64") and len(shape) >= 2 and numel >= 1024 and not any(
                    tok in name.lower() for tok in ("first_stage_model.", "vae.", "time_embed.", "label_emb.")
                ):
                    out_dtype = "F16"
                    out_nbytes = numel * 2
                else:
                    out_dtype = dtype
                    out_nbytes = end - begin

                out_header[name] = {
                    "dtype": out_dtype,
                    "shape": shape,
                    "data_offsets": [out_cursor, out_cursor + out_nbytes],
                }
                plan.append((name, dtype, shape, begin, end, out_dtype))
                out_cursor += out_nbytes

            hdr_bytes = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            # Pad header JSON with spaces to 8-byte alignment for mmap friendliness
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp_path.open("wb") as dst:
                dst.write(struct.pack("<Q", len(hdr_bytes)))
                dst.write(hdr_bytes)

                for _name, in_dtype, _shape, begin, end, out_dtype in plan:
                    src.seek(data_start + begin)
                    raw = src.read(end - begin)
                    if in_dtype == out_dtype:
                        dst.write(raw)
                    elif out_dtype == "F8_E4M3":
                        dst.write(raw_to_fp8_e4m3_bytes(raw, in_dtype))
                    elif out_dtype == "F16":
                        arr_f32 = _decode_tensor_to_f32(raw, in_dtype)
                        dst.write(arr_f32.astype("<f2").tobytes())
                    else:
                        dst.write(raw)

        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _align_up(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _convert_to_gguf(src_path: Path, dst_path: Path, fmt: str) -> None:
    """Convert `.safetensors` checkpoint into a GGUF v3 file (`q8_0` or `fp4` -> Q4_0)."""
    target_ggml_type = GGML_TYPE_Q4_0 if fmt == "fp4" else GGML_TYPE_Q8_0
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    try:
        with src_path.open("rb") as src:
            in_header, data_start = _read_safetensors_header(src)

            # Plan every tensor's GGUF type, reversed ne[], and aligned byte offset upfront.
            plan: list[tuple[str, str, list[int], int, int, int, int]] = []
            data_offset_cursor = 0

            for name, info in in_header.items():
                if name == "__metadata__":
                    continue
                low = name.lower()
                if low.endswith(".comfy_quant") or low.endswith(".scale_input"):
                    continue
                in_dtype = str(info["dtype"])
                if in_dtype == "U8":
                    continue
                shape = [int(d) for d in info["shape"]]
                begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])

                # Collapse 5D -> 4D just like safetensors_io.cpp, and make 0D scalars 1D [1]
                norm_shape = list(shape)
                if len(norm_shape) == 5:
                    norm_shape = [norm_shape[0] * norm_shape[1], norm_shape[2], norm_shape[3], norm_shape[4]]
                elif len(norm_shape) == 0:
                    norm_shape = [1]
                elif len(norm_shape) > 4:
                    continue

                numel = 1
                for d in norm_shape:
                    numel *= d

                # GGUF stores dimensions in ggml order: reversed PyTorch shape
                ne = list(reversed(norm_shape))

                if should_quantize_tensor(name, norm_shape, in_dtype, fmt):
                    out_type = target_ggml_type
                    n_blocks = numel // 32
                    out_nbytes = n_blocks * (18 if out_type == GGML_TYPE_Q4_0 else 34)
                elif in_dtype == "F16":
                    out_type = GGML_TYPE_F16
                    out_nbytes = numel * 2
                elif in_dtype == "BF16":
                    out_type = GGML_TYPE_F16
                    out_nbytes = numel * 2
                elif in_dtype in ("F32", "F64"):
                    # Keep 1D / small / sensitive tensors in F32 for numerical accuracy,
                    # store large non-quantized 2D+ tensors (e.g. 3x3 convs, VAE weights) in F16.
                    if len(norm_shape) >= 2 and numel >= 1024:
                        out_type = GGML_TYPE_F16
                        out_nbytes = numel * 2
                    else:
                        out_type = GGML_TYPE_F32
                        out_nbytes = numel * 4
                elif in_dtype == "F8_E4M3":
                    out_type = GGML_TYPE_F16
                    out_nbytes = numel * 2
                elif in_dtype in ("I32", "I64"):
                    out_type = GGML_TYPE_I32
                    out_nbytes = numel * 4
                elif in_dtype == "I16":
                    out_type = GGML_TYPE_I16
                    out_nbytes = numel * 2
                elif in_dtype == "I8":
                    out_type = GGML_TYPE_I8
                    out_nbytes = numel
                else:
                    continue

                aligned_off = _align_up(data_offset_cursor, GGUF_ALIGNMENT)
                plan.append((name, in_dtype, ne, begin, end, out_type, aligned_off))
                data_offset_cursor = aligned_off + out_nbytes

            # Serialize GGUF v3 header
            hdr = bytearray()
            hdr += GGUF_MAGIC
            hdr += struct.pack("<I", GGUF_VERSION)
            hdr += struct.pack("<Q", len(plan))
            hdr += struct.pack("<Q", 0)  # n_kv = 0 (default alignment is 32)

            for name, _in_dtype, ne, _begin, _end, out_type, rel_off in plan:
                name_b = name.encode("utf-8")
                hdr += struct.pack("<Q", len(name_b))
                hdr += name_b
                hdr += struct.pack("<I", len(ne))
                for dim in ne:
                    hdr += struct.pack("<Q", int(dim))
                hdr += struct.pack("<I", int(out_type))
                hdr += struct.pack("<Q", int(rel_off))

            pad_hdr = _align_up(len(hdr), GGUF_ALIGNMENT) - len(hdr)
            if pad_hdr:
                hdr += b"\x00" * pad_hdr

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp_path.open("wb") as dst:
                dst.write(hdr)
                written_data = 0

                for _name, in_dtype, _ne, begin, end, out_type, rel_off in plan:
                    if rel_off > written_data:
                        dst.write(b"\x00" * (rel_off - written_data))
                        written_data = rel_off

                    src.seek(data_start + begin)
                    raw = src.read(end - begin)

                    if out_type == GGML_TYPE_Q4_0:
                        arr_f32 = _decode_tensor_to_f32(raw, in_dtype)
                        out_bytes = quantize_q4_0(arr_f32)
                    elif out_type == GGML_TYPE_Q8_0:
                        arr_f32 = _decode_tensor_to_f32(raw, in_dtype)
                        out_bytes = quantize_q8_0(arr_f32)
                    elif out_type == GGML_TYPE_F16:
                        if in_dtype == "F16":
                            out_bytes = raw
                        else:
                            arr_f32 = _decode_tensor_to_f32(raw, in_dtype)
                            out_bytes = arr_f32.astype("<f2").tobytes()
                    elif out_type == GGML_TYPE_F32:
                        if in_dtype == "F32":
                            out_bytes = raw
                        else:
                            arr_f32 = _decode_tensor_to_f32(raw, in_dtype)
                            out_bytes = arr_f32.astype("<f4").tobytes()
                    elif out_type == GGML_TYPE_I32:
                        if in_dtype == "I32":
                            out_bytes = raw
                        else:
                            out_bytes = np.frombuffer(raw, dtype="<i8").astype("<i4").tobytes()
                    else:
                        out_bytes = raw

                    dst.write(out_bytes)
                    written_data += len(out_bytes)

        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def convert_sd_for_phone(
    src_path: Path,
    fmt: str,
    cache_dir: Path | None = None,
) -> tuple[Path, str]:
    """Return `(converted_path, download_filename)` for `src_path` in format `fmt`.

    If `fmt == "orig"` or `src_path` is not a `.safetensors` file, returns `(src_path, src_path.name)`.
    Converted files are cached by `(name, size, mtime_ns, fmt)` so repeated transfers or
    HTTP Range resumes return immediately.
    """
    norm = normalize_format(fmt)
    if norm == "orig" or src_path.suffix.lower() != ".safetensors":
        return src_path, src_path.name

    st = src_path.stat()
    out_name = output_filename_for(src_path.name, norm)
    sig = hashlib.sha256(
        f"{src_path.name}|{st.st_size}|{st.st_mtime_ns}|{norm}|v1".encode("utf-8")
    ).hexdigest()[:12]

    base_cache = cache_dir or (config.data_dir() / "phone_converted_sd")
    cached_file = base_cache / f"{sig}_{out_name}"

    with _CONVERT_LOCKS_GUARD:
        lock = _CONVERT_LOCKS.setdefault(str(cached_file), threading.Lock())

    with lock:
        if cached_file.is_file() and cached_file.stat().st_size > 0:
            return cached_file, out_name
        if norm == "fp8":
            _convert_to_fp8_safetensors(src_path, cached_file)
        else:
            _convert_to_gguf(src_path, cached_file, norm)
        return cached_file, out_name
