# SPDX-License-Identifier: Apache-2.0
"""Fast paths in front of two vendored ``ttaw.io`` functions, ``b64decode`` and ``decode_image`` (same results;
anything unusual goes the vendored way). :func:`install` puts them into ``ttaw.io``, whose ``decode_cameras`` /
``load_camera`` call them through the module globals; the server and the Python API install them, the vendored file is
not edited.

Wave 5 host acceleration:
- Baseline 8-bit RGB JPEG: OpenCV ``IMREAD_COLOR_RGB | IMREAD_IGNORE_ORIENTATION`` (skips in-place BGR->RGB pass when
  OpenCV >= 4.11 supports ``IMREAD_COLOR_RGB``; exact same pixels as ``IMREAD_COLOR`` + ``cvtColor``).
- 8-bit non-interlaced RGB/RGBA PNG (bytes and file paths): native ``libdeflate.so.0`` + SSE4.1/SSE2/AVX-512 row
  unfiltering (:mod:`._fast_native`, 3.5x faster than PIL, 2x faster than OpenCV libpng, bit-exact with PIL), with
  graceful fallback to OpenCV ``IMREAD_COLOR_RGB`` -> vendored PIL.
"""
from __future__ import annotations

import binascii
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from ..ttaw import io as tio
from . import _fast_native as _nat

__all__ = ["fast_b64decode", "fast_decode_image", "fast_load_image", "install"]

_B64_DECODE = tio.b64decode
_IMAGE_DECODE = tio.decode_image
_CV2_MOD: Any = False
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _cv2():
    global _CV2_MOD
    if _CV2_MOD is False:
        try:
            import cv2

            _CV2_MOD = cv2
        except ImportError:
            _CV2_MOD = None
    return _CV2_MOD


def _jpeg_sof0_rgb_size(raw: bytes) -> Optional[Tuple[int, int]]:
    """Fast pure-bytes header check for a complete baseline 8-bit 3-component YCbCr JPEG (SOF0, component IDs 1/2/3,
    no Adobe APP14, SOI..SOS..EOI). Returns ``(width, height)`` or ``None`` (fall back to PIL)."""
    n = len(raw)
    if n < 24 or raw[0] != 0xFF or raw[1] != 0xD8 or raw[2] != 0xFF or raw[-2] != 0xFF or raw[-1] != 0xD9:
        return None
    pos = 2
    size: Optional[Tuple[int, int]] = None
    while pos + 4 <= n:
        if raw[pos] != 0xFF:
            return None
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        m = raw[pos]
        pos += 1
        if m == 0xDA:  # SOS: header complete
            return size
        if m == 0xD9:  # EOI before SOS
            return None
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            continue
        if pos + 2 > n:
            return None
        seg_len = (raw[pos] << 8) | raw[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return None
        if m == 0xEE:  # Adobe APP14 (potential non-YCbCr / YCCK color transform): let PIL handle
            return None
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):  # SOF marker
            if m != 0xC0 or size is not None or seg_len != 17 or raw[pos + 2] != 8:
                return None
            h = (raw[pos + 3] << 8) | raw[pos + 4]
            w = (raw[pos + 5] << 8) | raw[pos + 6]
            if h == 0 or w == 0 or raw[pos + 7] != 3:
                return None
            if (raw[pos + 8], raw[pos + 11], raw[pos + 14]) != (1, 2, 3):
                return None
            size = (w, h)
        pos += seg_len
    return None


def _png_rgb8_size(raw: bytes) -> Optional[Tuple[int, int]]:
    """Fast pure-bytes check for a complete non-interlaced 8-bit RGB/RGBA PNG without tRNS (safe for cv2 fallback)."""
    n = len(raw)
    if n < 33 or raw[:8] != _PNG_SIG or raw[8:16] != b"\x00\x00\x00\x0dIHDR":
        return None
    w = int.from_bytes(raw[16:20], "big")
    h = int.from_bytes(raw[20:24], "big")
    if w == 0 or h == 0 or raw[24] != 8 or raw[25] not in (2, 6) or raw[26] != 0 or raw[27] != 0 or raw[28] != 0:
        return None
    pos = 33
    saw_idat = False
    while pos + 12 <= n:
        clen = int.from_bytes(raw[pos:pos + 4], "big")
        if clen > n - pos - 12:
            return None
        ctype = raw[pos + 4:pos + 8]
        if ctype == b"IDAT":
            saw_idat = True
        elif ctype == b"IEND":
            return (w, h) if saw_idat else None
        elif ctype == b"tRNS":
            return None
        pos += 12 + clen
    return None


def _cv2_decode_rgb(raw: bytes, size: Tuple[int, int]) -> Optional[np.ndarray]:
    cv2 = _cv2()
    if cv2 is None:
        return None
    flag_rgb = getattr(cv2, "IMREAD_COLOR_RGB", None)
    if flag_rgb is not None:
        a = cv2.imdecode(np.frombuffer(raw, np.uint8), flag_rgb | cv2.IMREAD_IGNORE_ORIENTATION)
        if a is not None and a.ndim == 3 and (a.shape[1], a.shape[0]) == size:
            return a
        return None
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if a is not None and a.ndim == 3 and (a.shape[1], a.shape[0]) == size:
        return cv2.cvtColor(a, cv2.COLOR_BGR2RGB, dst=a)
    return None


def fast_b64decode(s, *, field="data", max_bytes=None):
    """``ttaw.io.b64decode`` for plain standard base64 (what the clients send) in one strict ``binascii`` pass; data:
    URIs, whitespace, the URL-safe alphabet, missing padding, too large or invalid input: the vendored function (its
    checks and messages)."""
    if isinstance(s, str) and s and not s.startswith("data:") and \
            (max_bytes is None or len(s) * 3 // 4 <= max_bytes + 3):
        try:
            raw = binascii.a2b_base64(s, strict_mode=True)
        except (binascii.Error, ValueError, TypeError):
            raw = None
        if raw:
            return raw
    return _B64_DECODE(s, field=field, max_bytes=max_bytes)


def fast_decode_image(raw, *, fmt="auto", max_side=8192, dst: Optional[np.ndarray] = None):
    """``ttaw.io.decode_image`` accelerated for baseline RGB JPEGs (OpenCV ``IMREAD_COLOR_RGB``) and 8-bit
    non-interlaced RGB/RGBA PNGs (native ``libdeflate`` + SIMD unfilter -> OpenCV fallback). Anything unusual
    (progressive / grey / CMYK / Adobe APP14 JPEGs, grey/palette/16-bit/interlaced/tRNS PNGs, truncated files, npy)
    goes to the vendored PIL decoder (exact same pixels and errors)."""
    if isinstance(raw, (bytes, bytearray)):
        if fmt in ("auto", "png") and len(raw) >= 33 and raw[:8] == _PNG_SIG:
            arr = _nat.decode_png_rgb8_buf(raw, max_side=max_side, dst=dst)
            if arr is not None:
                return arr
            size = _png_rgb8_size(raw)
            if size is not None and max(size) <= max_side:
                arr = _cv2_decode_rgb(raw, size)
                if arr is not None:
                    return arr
        elif fmt in ("auto", "jpeg", "jpg"):
            size = _jpeg_sof0_rgb_size(raw)
            if size is not None and max(size) <= max_side:
                arr = _cv2_decode_rgb(raw, size)
                if arr is not None:
                    return arr
    return _IMAGE_DECODE(raw, fmt=fmt, max_side=max_side)


def fast_load_image(image: Any, *, max_side: int = 8192, dst: Optional[np.ndarray] = None) -> np.ndarray:
    """``ttaw.io.load_image`` with zero-allocation direct PNG file decode into ``dst`` (when provided and large
    enough) and fast in-memory JPEG/PNG decoding."""
    if isinstance(image, (str, Path)):
        p = os.fspath(image)
        if not p.lower().endswith((".jpg", ".jpeg", ".npy")):
            arr = _nat.decode_png_rgb8_file(p, max_side=max_side, dst=dst)
            if arr is not None:
                return arr
        return fast_decode_image(Path(image).read_bytes(), max_side=max_side, dst=dst)
    if isinstance(image, (bytes, bytearray, memoryview)):
        return fast_decode_image(bytes(image) if isinstance(image, memoryview) else image,
                                 max_side=max_side, dst=dst)
    return tio.load_image(image)


def install() -> None:
    """Route ``ttaw.io.b64decode`` / ``ttaw.io.decode_image`` through the fast paths (idempotent)."""
    tio.b64decode = fast_b64decode
    tio.decode_image = fast_decode_image
