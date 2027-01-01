# SPDX-License-Identifier: Apache-2.0
"""Self-contained native CPU acceleration helpers for METEOR 2 host stages (no ttnn, no device).

Auto-compiles a small C shared library once per source hash via ``gcc -O3 -march=native`` into ``/tmp`` using atomic
write-and-rename. Every entry point returns ``None`` (or falls back cleanly to OpenCV / NumPy) if ``gcc`` is absent,
compilation fails, or ``METEOR2_FAST_NATIVE=0`` is set.

Accelerated kernels (all strictly IEEE-754 / exact spec, zero frame caching):
- ``decode_png_rgb8_buf`` / ``decode_png_rgb8_file``: system ``libdeflate.so.0`` (dlopen) + SSE4.1/SSE2/AVX-512 PNG
  row unfilter with thread-local reusable scratch buffers (zero per-frame ``mmap``/page-faults; bit-exact with PIL).
- ``s2d_from_canvas_u8``: SSSE3 2x2 space-to-depth interleave ``[2H, 2W, 3] -> [H, W, 12]`` (bit-exact with ``cv2.merge``).
- ``occ_mod10_u8``: AVX-512/auto-vectorized exact ``uint8 % 10`` for all 256 values ``0..255``.
- ``find_peaks_sparse_f32``: AVX-512 sparse 5x5 local-maximum scanner (bit-exact with fp64 ``max5(sigmoid(hm))``).
- ``EgoNativeRunner``: single-call AVX-512 FMA ``EgoHead`` forward using a zero-spin condvar pthread team
  (0% CPU when idle so it never contends with camera threads; fixed per-row reduction order -> 100% deterministic).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

__all__ = [
    "native_available",
    "decode_png_rgb8_buf",
    "decode_png_rgb8_file",
    "s2d_from_canvas_u8",
    "occ_mod10_u8",
    "find_peaks_sparse_f32",
    "EgoNativeRunner",
]

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <pthread.h>
#include <immintrin.h>

/* =========================================================================
 * 1. libdeflate + SIMD PNG RGB/RGBA 8-bit non-interlaced decoder
 * ========================================================================= */
typedef struct libdeflate_decompressor libdeflate_decompressor;
typedef libdeflate_decompressor *(*fn_alloc_t)(void);
typedef void (*fn_free_t)(libdeflate_decompressor *);
typedef int (*fn_zlib_decomp_t)(libdeflate_decompressor *, const void *, size_t, void *, size_t, size_t *);

static pthread_once_t g_deflate_once = PTHREAD_ONCE_INIT;
static fn_alloc_t g_alloc = NULL;
static fn_free_t g_free = NULL;
static fn_zlib_decomp_t g_zlib = NULL;

static pthread_key_t g_tls_key;
static int g_tls_key_ok = 0;

typedef struct {
    libdeflate_decompressor *dec;
    uint8_t *file_buf;
    size_t file_cap;
    uint8_t *idat_buf;
    size_t idat_cap;
    uint8_t *raw_buf;
    size_t raw_cap;
} TlsScratch;

static void destroy_tls_scratch(void *p) {
    TlsScratch *s = (TlsScratch *)p;
    if (!s) return;
    if (s->dec && g_free) g_free(s->dec);
    free(s->file_buf);
    free(s->idat_buf);
    free(s->raw_buf);
    free(s);
}

static void init_libdeflate_once(void) {
    if (pthread_key_create(&g_tls_key, destroy_tls_scratch) == 0) {
        g_tls_key_ok = 1;
    }
    static const char *names[] = {
        "libdeflate.so.0",
        "/usr/lib/x86_64-linux-gnu/libdeflate.so.0",
        "/usr/lib64/libdeflate.so.0",
        "libdeflate.so",
        NULL
    };
    for (int i = 0; names[i]; ++i) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (h) {
            fn_alloc_t a = (fn_alloc_t)dlsym(h, "libdeflate_alloc_decompressor");
            fn_free_t f = (fn_free_t)dlsym(h, "libdeflate_free_decompressor");
            fn_zlib_decomp_t z = (fn_zlib_decomp_t)dlsym(h, "libdeflate_zlib_decompress");
            if (a && f && z) {
                g_alloc = a;
                g_free = f;
                g_zlib = z;
                break;
            }
        }
    }
}

static inline TlsScratch *get_tls_scratch(void) {
    pthread_once(&g_deflate_once, init_libdeflate_once);
    if (!g_zlib || !g_tls_key_ok) return NULL;
    TlsScratch *s = (TlsScratch *)pthread_getspecific(g_tls_key);
    if (__builtin_expect(!s, 0)) {
        s = (TlsScratch *)calloc(1, sizeof(TlsScratch));
        if (!s) return NULL;
        s->dec = g_alloc();
        if (!s->dec) {
            free(s);
            return NULL;
        }
        if (pthread_setspecific(g_tls_key, s) != 0) {
            destroy_tls_scratch(s);
            return NULL;
        }
    }
    return s;
}

static inline uint8_t *ensure_buf(uint8_t **ptr, size_t *cap, size_t need) {
    if (__builtin_expect(*cap < need, 0)) {
        size_t ncap = need < 65536 ? 65536 : need + (need >> 2);
        uint8_t *p = (uint8_t *)realloc(*ptr, ncap);
        if (!p) return NULL;
        *ptr = p;
        *cap = ncap;
    }
    return *ptr;
}

static inline uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void unfilter_sub3(uint8_t *dst, const uint8_t *src, size_t row_bytes) {
    uint8_t a0 = src[0], a1 = src[1], a2 = src[2];
    dst[0] = a0; dst[1] = a1; dst[2] = a2;
    size_t x = 3;
#if defined(__SSE2__)
    __m128i a = _mm_cvtsi32_si128((int)((uint32_t)a0 | ((uint32_t)a1 << 8) | ((uint32_t)a2 << 16)));
    for (; x + 4 <= row_bytes; x += 3) {
        uint32_t s32;
        memcpy(&s32, src + x, 4);
        a = _mm_add_epi8(a, _mm_cvtsi32_si128((int)s32));
        uint32_t d32 = (uint32_t)_mm_cvtsi128_si32(a);
        memcpy(dst + x, &d32, 4);
    }
    uint32_t tail = (uint32_t)_mm_cvtsi128_si32(a);
    a0 = (uint8_t)tail; a1 = (uint8_t)(tail >> 8); a2 = (uint8_t)(tail >> 16);
#endif
    for (; x < row_bytes; x += 3) {
        a0 = (uint8_t)(a0 + src[x]);
        a1 = (uint8_t)(a1 + src[x + 1]);
        a2 = (uint8_t)(a2 + src[x + 2]);
        dst[x] = a0; dst[x + 1] = a1; dst[x + 2] = a2;
    }
}

static inline void unfilter_up(uint8_t *dst, const uint8_t *src, const uint8_t *prev, size_t row_bytes) {
    size_t x = 0;
#if defined(__AVX512BW__)
    for (; x + 64 <= row_bytes; x += 64) {
        __m512i s = _mm512_loadu_si512((const void *)(src + x));
        __m512i p = _mm512_loadu_si512((const void *)(prev + x));
        _mm512_storeu_si512((void *)(dst + x), _mm512_add_epi8(s, p));
    }
#endif
#if defined(__AVX2__)
    for (; x + 32 <= row_bytes; x += 32) {
        __m256i s = _mm256_loadu_si256((const __m256i *)(src + x));
        __m256i p = _mm256_loadu_si256((const __m256i *)(prev + x));
        _mm256_storeu_si256((__m256i *)(dst + x), _mm256_add_epi8(s, p));
    }
#endif
    for (; x < row_bytes; ++x) dst[x] = (uint8_t)(src[x] + prev[x]);
}

static inline void unfilter_avg3(uint8_t *dst, const uint8_t *src, const uint8_t *prev, size_t row_bytes) {
    uint8_t a0 = (uint8_t)(src[0] + (prev[0] >> 1));
    uint8_t a1 = (uint8_t)(src[1] + (prev[1] >> 1));
    uint8_t a2 = (uint8_t)(src[2] + (prev[2] >> 1));
    dst[0] = a0; dst[1] = a1; dst[2] = a2;
    size_t x = 3;
#if defined(__SSE2__)
    const __m128i ones = _mm_set1_epi8(1);
    __m128i a = _mm_cvtsi32_si128((int)((uint32_t)a0 | ((uint32_t)a1 << 8) | ((uint32_t)a2 << 16)));
    for (; x + 4 <= row_bytes; x += 3) {
        uint32_t s32, b32;
        memcpy(&s32, src + x, 4);
        memcpy(&b32, prev + x, 4);
        __m128i s = _mm_cvtsi32_si128((int)s32);
        __m128i b = _mm_cvtsi32_si128((int)b32);
        __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), ones));
        a = _mm_add_epi8(s, avg);
        uint32_t d32 = (uint32_t)_mm_cvtsi128_si32(a);
        memcpy(dst + x, &d32, 4);
    }
    uint32_t tail = (uint32_t)_mm_cvtsi128_si32(a);
    a0 = (uint8_t)tail; a1 = (uint8_t)(tail >> 8); a2 = (uint8_t)(tail >> 16);
#endif
    for (; x < row_bytes; x += 3) {
        a0 = (uint8_t)(src[x] + (((unsigned)a0 + prev[x]) >> 1));
        a1 = (uint8_t)(src[x + 1] + (((unsigned)a1 + prev[x + 1]) >> 1));
        a2 = (uint8_t)(src[x + 2] + (((unsigned)a2 + prev[x + 2]) >> 1));
        dst[x] = a0; dst[x + 1] = a1; dst[x + 2] = a2;
    }
}

static inline void unfilter_avg3_row0(uint8_t *dst, const uint8_t *src, size_t row_bytes) {
    uint8_t a0 = src[0], a1 = src[1], a2 = src[2];
    dst[0] = a0; dst[1] = a1; dst[2] = a2;
    for (size_t x = 3; x < row_bytes; x += 3) {
        a0 = (uint8_t)(src[x] + (a0 >> 1));
        a1 = (uint8_t)(src[x + 1] + (a1 >> 1));
        a2 = (uint8_t)(src[x + 2] + (a2 >> 1));
        dst[x] = a0; dst[x + 1] = a1; dst[x + 2] = a2;
    }
}

static inline uint8_t paeth_scalar(int a, int b, int c) {
    int p = a + b - c;
    int pa = p > a ? p - a : a - p;
    int pb = p > b ? p - b : b - p;
    int pc = p > c ? p - c : c - p;
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static inline void unfilter_paeth3(uint8_t *dst, const uint8_t *src, const uint8_t *prev, size_t row_bytes) {
    uint8_t a0 = (uint8_t)(src[0] + prev[0]);
    uint8_t a1 = (uint8_t)(src[1] + prev[1]);
    uint8_t a2 = (uint8_t)(src[2] + prev[2]);
    dst[0] = a0; dst[1] = a1; dst[2] = a2;
    size_t x = 3;
#if defined(__SSE4_1__)
    if (row_bytes >= 6) {
        uint32_t bprev32;
        memcpy(&bprev32, prev, 4);
        __m128i c16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)bprev32));
        __m128i a16 = _mm_cvtepu8_epi16(
            _mm_cvtsi32_si128((int)((uint32_t)a0 | ((uint32_t)a1 << 8) | ((uint32_t)a2 << 16))));
        const __m128i mask_ff = _mm_set1_epi16(0x00FF);
        const __m128i mask_lo = _mm_setr_epi8(0, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        for (; x + 4 <= row_bytes; x += 3) {
            uint32_t s32, b32;
            memcpy(&s32, src + x, 4);
            memcpy(&b32, prev + x, 4);
            __m128i b16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)b32));
            __m128i s16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)s32));
            __m128i db = _mm_sub_epi16(b16, c16);
            __m128i da = _mm_sub_epi16(a16, c16);
            __m128i pa = _mm_abs_epi16(db);
            __m128i pb = _mm_abs_epi16(da);
            __m128i pc = _mm_abs_epi16(_mm_add_epi16(db, da));
            __m128i pb_lt_pa = _mm_cmpgt_epi16(pa, pb);
            __m128i pred_ab = _mm_blendv_epi8(a16, b16, pb_lt_pa);
            __m128i min_ab = _mm_min_epi16(pa, pb);
            __m128i pc_lt = _mm_cmpgt_epi16(min_ab, pc);
            __m128i pred = _mm_blendv_epi8(pred_ab, c16, pc_lt);
            a16 = _mm_and_si128(_mm_add_epi16(s16, pred), mask_ff);
            uint32_t d32 = (uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(a16, mask_lo));
            memcpy(dst + x, &d32, 4);
            c16 = b16;
        }
        uint32_t tail = (uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(a16, mask_lo));
        a0 = (uint8_t)tail; a1 = (uint8_t)(tail >> 8); a2 = (uint8_t)(tail >> 16);
    }
#endif
    for (; x < row_bytes; x += 3) {
        a0 = (uint8_t)(src[x] + paeth_scalar(a0, prev[x], prev[x - 3]));
        a1 = (uint8_t)(src[x + 1] + paeth_scalar(a1, prev[x + 1], prev[x - 2]));
        a2 = (uint8_t)(src[x + 2] + paeth_scalar(a2, prev[x + 2], prev[x - 1]));
        dst[x] = a0; dst[x + 1] = a1; dst[x + 2] = a2;
    }
}

int decode_png_rgb8_buf(
    const uint8_t *png, size_t png_len,
    uint8_t *dst, size_t dst_cap,
    int max_side, int *out_w, int *out_h
) {
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    TlsScratch *tls = get_tls_scratch();
    if (!tls || !png || png_len < 33 || memcmp(png, sig, 8) != 0) return -1;

    uint32_t ihdr_len = rd_be32(png + 8);
    if (ihdr_len != 13 || memcmp(png + 12, "IHDR", 4) != 0) return -2;
    uint32_t w = rd_be32(png + 16);
    uint32_t h = rd_be32(png + 20);
    uint8_t bd = png[24], ct = png[25], comp = png[26], flt = png[27], ilace = png[28];
    if (w == 0 || h == 0 || max_side <= 0 || w > (uint32_t)max_side || h > (uint32_t)max_side) return -3;
    if (bd != 8 || (ct != 2 && ct != 6) || comp != 0 || flt != 0 || ilace != 0) return -4;

    *out_w = (int)w;
    *out_h = (int)h;
    size_t rgb_bytes = (size_t)w * (size_t)h * 3;
    if (dst == NULL || dst_cap < rgb_bytes) return -5;

    const uint8_t *single_idat = NULL;
    size_t single_idat_len = 0;
    size_t idat_len = 0;
    int idat_count = 0;
    int saw_iend = 0;
    size_t pos = 33;
    while (pos + 12 <= png_len) {
        uint32_t clen = rd_be32(png + pos);
        if ((size_t)clen > png_len - pos - 12) return -6;
        const uint8_t *ctype = png + pos + 4;
        const uint8_t *cdata = png + pos + 8;
        if (memcmp(ctype, "IDAT", 4) == 0) {
            if (idat_count == 0) {
                single_idat = cdata;
                single_idat_len = clen;
            } else {
                if (idat_count == 1) {
                    uint8_t *ib = ensure_buf(&tls->idat_buf, &tls->idat_cap, single_idat_len + clen);
                    if (!ib) return -7;
                    memcpy(ib, single_idat, single_idat_len);
                    idat_len = single_idat_len;
                }
                uint8_t *ib = ensure_buf(&tls->idat_buf, &tls->idat_cap, idat_len + clen);
                if (!ib) return -7;
                memcpy(ib + idat_len, cdata, clen);
                idat_len += clen;
            }
            idat_count++;
        } else if (memcmp(ctype, "IEND", 4) == 0) {
            saw_iend = 1;
            break;
        } else if (memcmp(ctype, "tRNS", 4) == 0) {
            return -8;
        }
        pos += 12 + (size_t)clen;
    }
    if (!saw_iend || idat_count == 0) return -9;

    const uint8_t *zsrc = (idat_count == 1) ? single_idat : tls->idat_buf;
    size_t zlen = (idat_count == 1) ? single_idat_len : idat_len;

    size_t bpp = (ct == 2) ? 3 : 4;
    size_t row_bytes = (size_t)w * bpp;
    size_t stride = 1 + row_bytes;
    size_t raw_need = (size_t)h * stride;
    uint8_t *raw = ensure_buf(&tls->raw_buf, &tls->raw_cap, raw_need + 16);
    if (!raw) return -10;

    size_t actual_out = 0;
    int res = g_zlib(tls->dec, zsrc, zlen, raw, raw_need, &actual_out);
    if (res != 0 || actual_out != raw_need) return -12;

    if (ct == 2) {
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t *srow = raw + (size_t)y * stride;
            uint8_t ft = srow[0];
            const uint8_t *s = srow + 1;
            uint8_t *d = dst + (size_t)y * row_bytes;
            const uint8_t *p = (y > 0) ? (d - row_bytes) : NULL;
            switch (ft) {
                case 0: memcpy(d, s, row_bytes); break;
                case 1: unfilter_sub3(d, s, row_bytes); break;
                case 2:
                    if (p) unfilter_up(d, s, p, row_bytes);
                    else memcpy(d, s, row_bytes);
                    break;
                case 3:
                    if (p) unfilter_avg3(d, s, p, row_bytes);
                    else unfilter_avg3_row0(d, s, row_bytes);
                    break;
                case 4:
                    if (p) unfilter_paeth3(d, s, p, row_bytes);
                    else unfilter_sub3(d, s, row_bytes);
                    break;
                default: return -13;
            }
        }
        return 0;
    }

    /* RGBA (ct=6): unfilter in-place in raw (d < s strictly for all y), then strip alpha -> RGB */
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t *srow = raw + (size_t)y * stride;
        uint8_t ft = srow[0];
        uint8_t *d = raw + (size_t)y * row_bytes;
        const uint8_t *s = srow + 1;
        const uint8_t *p = (y > 0) ? (d - row_bytes) : NULL;
        switch (ft) {
            case 0: memmove(d, s, row_bytes); break;
            case 1:
                for (size_t x = 0; x < 4; ++x) d[x] = s[x];
                for (size_t x = 4; x < row_bytes; ++x) d[x] = (uint8_t)(s[x] + d[x - 4]);
                break;
            case 2:
                if (p) unfilter_up(d, s, p, row_bytes);
                else memmove(d, s, row_bytes);
                break;
            case 3:
                if (p) {
                    for (size_t x = 0; x < 4; ++x) d[x] = (uint8_t)(s[x] + (p[x] >> 1));
                    for (size_t x = 4; x < row_bytes; ++x) d[x] = (uint8_t)(s[x] + (((unsigned)d[x - 4] + p[x]) >> 1));
                } else {
                    for (size_t x = 0; x < 4; ++x) d[x] = s[x];
                    for (size_t x = 4; x < row_bytes; ++x) d[x] = (uint8_t)(s[x] + (d[x - 4] >> 1));
                }
                break;
            case 4:
                if (p) {
                    for (size_t x = 0; x < 4; ++x) d[x] = (uint8_t)(s[x] + p[x]);
                    for (size_t x = 4; x < row_bytes; ++x) d[x] = (uint8_t)(s[x] + paeth_scalar(d[x - 4], p[x], p[x - 4]));
                } else {
                    for (size_t x = 0; x < 4; ++x) d[x] = s[x];
                    for (size_t x = 4; x < row_bytes; ++x) d[x] = (uint8_t)(s[x] + d[x - 4]);
                }
                break;
            default: return -13;
        }
        uint8_t *out = dst + (size_t)y * (size_t)w * 3;
        for (uint32_t x = 0; x < w; ++x) {
            out[3 * x] = d[4 * x];
            out[3 * x + 1] = d[4 * x + 1];
            out[3 * x + 2] = d[4 * x + 2];
        }
    }
    return 0;
}

int decode_png_rgb8_file(const char *path, uint8_t *dst, size_t dst_cap, int max_side, int *out_w, int *out_h) {
    TlsScratch *tls = get_tls_scratch();
    if (!tls || !path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -20;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 33 || st.st_size > 64 * 1024 * 1024) {
        close(fd);
        return -21;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *fbuf = ensure_buf(&tls->file_buf, &tls->file_cap, sz);
    if (!fbuf) {
        close(fd);
        return -22;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, fbuf + got, sz - got);
        if (n <= 0) {
            close(fd);
            return -23;
        }
        got += (size_t)n;
    }
    close(fd);
    return decode_png_rgb8_buf(fbuf, sz, dst, dst_cap, max_side, out_w, out_h);
}

/* =========================================================================
 * 2. SSSE3 Space-to-Depth: [2*H, 2*W, 3] -> [H, W, 12]
 * ========================================================================= */
void s2d_from_canvas_u8(const uint8_t * __restrict canvas, uint8_t * __restrict out, int H, int W) {
    const size_t row_bytes = (size_t)W * 6;
#if defined(__SSSE3__)
    const __m128i sh0 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1, -1, 6, 7, 8, 9);
    const __m128i sh1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, -1);
    const __m128i sh2 = _mm_setr_epi8(10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sh3 = _mm_setr_epi8(-1, -1, 6, 7, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1);
#endif
    for (int y = 0; y < H; ++y) {
        const uint8_t *r0 = canvas + (size_t)(2 * y) * row_bytes;
        const uint8_t *r1 = r0 + row_bytes;
        uint8_t *d = out + (size_t)y * ((size_t)W * 12);
        int x = 0;
#if defined(__SSSE3__)
        for (; x + 2 < W; x += 2) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r0 + (size_t)x * 6));
            __m128i b = _mm_loadu_si128((const __m128i *)(r1 + (size_t)x * 6));
            __m128i lo = _mm_or_si128(_mm_shuffle_epi8(a, sh0), _mm_shuffle_epi8(b, sh1));
            __m128i hi = _mm_or_si128(_mm_shuffle_epi8(a, sh2), _mm_shuffle_epi8(b, sh3));
            _mm_storeu_si128((__m128i *)(d + (size_t)x * 12), lo);
            _mm_storel_epi64((__m128i *)(d + (size_t)x * 12 + 16), hi);
        }
#endif
        for (; x < W; ++x) {
            memcpy(d + (size_t)x * 12, r0 + (size_t)x * 6, 6);
            memcpy(d + (size_t)x * 12 + 6, r1 + (size_t)x * 6, 6);
        }
    }
}

/* =========================================================================
 * 3. Exact uint8 % 10 for ALL 0..255 (auto-vectorizes to AVX-512 / AVX2)
 * ========================================================================= */
void occ_mod10_u8(const uint8_t * __restrict src, uint8_t * __restrict dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t x = src[i];
        uint8_t q = (uint8_t)(((uint32_t)x * 205u) >> 11);
        dst[i] = (uint8_t)(x - (uint8_t)(q * 10u));
    }
}

/* =========================================================================
 * 4. AVX-512 Exact Sparse 5x5 Local Maximum Scanner
 *    Returns candidate count >= 0, or -1 if fallback to fp64 max5 is needed
 *    (any element >= 22.0f, any NaN, or candidate count > max_out).
 * ========================================================================= */
int find_peaks_sparse_f32(
    const float * __restrict h, int H, int W, float t_lo,
    int32_t * __restrict out_cells, float * __restrict out_vals, float * __restrict out_mx,
    int max_out
) {
    const int N = H * W;
    const int near_zero = (t_lo <= 1e-15f);
    int cnt = 0;
    int i = 0;
#if defined(__AVX512F__)
    const __m512 vt = _mm512_set1_ps(t_lo);
    const __m512 v22 = _mm512_set1_ps(22.0f);
    for (; i + 16 <= N; i += 16) {
        __m512 v = _mm512_loadu_ps(h + i);
        /* _CMP_NLT_UQ matches both (v >= t_lo) AND NaN with zero extra instructions */
        __mmask16 m = _mm512_cmp_ps_mask(v, vt, _CMP_NLT_UQ);
        if (__builtin_expect(m != 0, 0)) {
            if (_mm512_cmp_ps_mask(v, v22, _CMP_NLT_UQ) != 0) return -1;
            while (m) {
                int bit = __builtin_ctz((unsigned)m);
                m &= (m - 1);
                int cell = i + bit;
                float val = h[cell];
                if (!(val < 22.0f)) return -1;
                int r = cell / W;
                int q = cell - r * W;
                int r0 = r > 2 ? r - 2 : 0;
                int r1 = r + 3 < H ? r + 3 : H;
                int q0 = q > 2 ? q - 2 : 0;
                int q1 = q + 3 < W ? q + 3 : W;
                float mx = val;
                for (int rr = r0; rr < r1; ++rr) {
                    const float *row = h + rr * W;
                    for (int qq = q0; qq < q1; ++qq) {
                        float nb = row[qq];
                        if (__builtin_expect(nb != nb, 0)) return -1;
                        if (nb > mx) mx = nb;
                    }
                }
                if (mx >= 22.0f) return -1;
                if (val >= mx || (near_zero && mx > -1e-15f && mx < 1e-15f)) {
                    if (cnt >= max_out) return -1;
                    out_cells[cnt] = cell;
                    out_vals[cnt] = val;
                    out_mx[cnt] = mx;
                    cnt++;
                }
            }
        }
    }
#endif
    for (; i < N; ++i) {
        float val = h[i];
        if (!(val < t_lo)) {
            if (!(val < 22.0f)) return -1;
            int r = i / W;
            int q = i - r * W;
            int r0 = r > 2 ? r - 2 : 0;
            int r1 = r + 3 < H ? r + 3 : H;
            int q0 = q > 2 ? q - 2 : 0;
            int q1 = q + 3 < W ? q + 3 : W;
            float mx = val;
            for (int rr = r0; rr < r1; ++rr) {
                const float *row = h + rr * W;
                for (int qq = q0; qq < q1; ++qq) {
                    float nb = row[qq];
                    if (__builtin_expect(nb != nb, 0)) return -1;
                    if (nb > mx) mx = nb;
                }
            }
            if (mx >= 22.0f) return -1;
            if (val >= mx || (near_zero && mx > -1e-15f && mx < 1e-15f)) {
                if (cnt >= max_out) return -1;
                out_cells[cnt] = i;
                out_vals[cnt] = val;
                out_mx[cnt] = mx;
                cnt++;
            }
        }
    }
    return cnt;
}

/* =========================================================================
 * 5. Single-call AVX-512 FMA EgoHead with zero-spin condvar pthread team
 * ========================================================================= */
static inline float dot_f32(const float * __restrict w, const float * __restrict x, int K) {
    int k = 0;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    for (; k + 32 <= K; k += 32) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + k),      _mm512_loadu_ps(x + k),      a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + k + 16), _mm512_loadu_ps(x + k + 16), a1);
    }
    a0 = _mm512_add_ps(a0, a1);
    for (; k + 16 <= K; k += 16)
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + k), _mm512_loadu_ps(x + k), a0);
    float acc = _mm512_reduce_add_ps(a0);
    for (; k < K; ++k) acc += w[k] * x[k];
    return acc;
#elif defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; k + 16 <= K; k += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k),     _mm256_loadu_ps(x + k),     a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; k < K; ++k) acc += w[k] * x[k];
    return acc;
#else
    float acc = 0.0f;
    for (; k < K; ++k) acc += w[k] * x[k];
    return acc;
#endif
}

static void sgemv_rows(
    const float * __restrict W, const float * __restrict x,
    const float * __restrict bias, const float * __restrict add,
    float * __restrict y, int r0, int r1, int K, int relu
) {
    int r = r0;
#if defined(__AVX512F__)
    for (; r + 4 <= r1; r += 4) {
        const float *w0 = W + (size_t)r * K;
        const float *w1 = w0 + K;
        const float *w2 = w1 + K;
        const float *w3 = w2 + K;
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
        __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            c0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), xv, c0);
            c1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), xv, c1);
            c2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + k), xv, c2);
            c3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + k), xv, c3);
        }
        float v0 = _mm512_reduce_add_ps(c0);
        float v1 = _mm512_reduce_add_ps(c1);
        float v2 = _mm512_reduce_add_ps(c2);
        float v3 = _mm512_reduce_add_ps(c3);
        for (; k < K; ++k) {
            float xv = x[k];
            v0 += w0[k] * xv; v1 += w1[k] * xv; v2 += w2[k] * xv; v3 += w3[k] * xv;
        }
        if (bias) { v0 += bias[r]; v1 += bias[r + 1]; v2 += bias[r + 2]; v3 += bias[r + 3]; }
        if (add)  { v0 += add[r];  v1 += add[r + 1];  v2 += add[r + 2];  v3 += add[r + 3]; }
        if (relu) {
            if (v0 < 0.0f) v0 = 0.0f; if (v1 < 0.0f) v1 = 0.0f;
            if (v2 < 0.0f) v2 = 0.0f; if (v3 < 0.0f) v3 = 0.0f;
        }
        y[r] = v0; y[r + 1] = v1; y[r + 2] = v2; y[r + 3] = v3;
    }
#endif
    for (; r < r1; ++r) {
        float v = dot_f32(W + (size_t)r * K, x, K);
        if (bias) v += bias[r];
        if (add) v += add[r];
        if (relu && v < 0.0f) v = 0.0f;
        y[r] = v;
    }
}

static void sgemm3_rows(
    const float * __restrict W_T, const float * __restrict X,
    const float * __restrict bias, float * __restrict Y,
    int r0, int r1, int N, int K, int relu
) {
    const float *x0 = X, *x1 = X + K, *x2 = X + 2 * K;
    float *y0 = Y, *y1 = Y + N, *y2 = Y + 2 * N;
    for (int r = r0; r < r1; ++r) {
        const float *w = W_T + (size_t)r * K;
        int k = 0;
#if defined(__AVX512F__)
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps();
        for (; k + 16 <= K; k += 16) {
            __m512 wv = _mm512_loadu_ps(w + k);
            c0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), c0);
            c1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), c1);
            c2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), c2);
        }
        float v0 = _mm512_reduce_add_ps(c0);
        float v1 = _mm512_reduce_add_ps(c1);
        float v2 = _mm512_reduce_add_ps(c2);
#else
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
#endif
        for (; k < K; ++k) {
            float wv = w[k];
            v0 += wv * x0[k]; v1 += wv * x1[k]; v2 += wv * x2[k];
        }
        if (bias) { float b = bias[r]; v0 += b; v1 += b; v2 += b; }
        if (relu) {
            if (v0 < 0.0f) v0 = 0.0f; if (v1 < 0.0f) v1 = 0.0f; if (v2 < 0.0f) v2 = 0.0f;
        }
        y0[r] = v0; y1[r] = v1; y2[r] = v2;
    }
}

#define EGO_MAX_W 15
typedef struct {
    int phase;
    int nt;
    const float *mlp0_w, *mlp0_b, *h_eh, *cat6;
    float *h_out;
    const float *bp0_w, *bp0_b, *tok;
    float *bp_mid;
    const float *k0_w, *k0_b, *rt_part, *cat7;
    float *shared;
    const float *k2_wt, *k2_b, *k1;
    float *k2_out;
} EgoTask;

static pthread_mutex_t g_ego_api_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done = PTHREAD_COND_INITIALIZER;
static pthread_t g_t[EGO_MAX_W];
static int g_nw = 0, g_gen = 0, g_dc = 0;
static EgoTask g_task;

static void exec_ego_chunk(int tid, const EgoTask *t) {
    int nt = t->nt;
    if (t->phase == 1) {
        int tot = 768; /* [0..256)=mlp0, [256..768)=bp0 */
        int s = (tot * tid) / nt;
        int e = (tot * (tid + 1)) / nt;
        if (s < 256) {
            int e0 = e < 256 ? e : 256;
            sgemv_rows(t->mlp0_w, t->cat6, t->mlp0_b, t->h_eh, t->h_out, s, e0, 2561, 1);
        }
        if (e > 256) {
            int s1 = s > 256 ? s - 256 : 0;
            int e1 = e - 256;
            sgemv_rows(t->bp0_w, t->tok, t->bp0_b, NULL, t->bp_mid, s1, e1, 2560, 1);
        }
    } else if (t->phase == 2) {
        int s = (512 * tid) / nt, e = (512 * (tid + 1)) / nt;
        if (s < e) sgemv_rows(t->k0_w, t->cat7, t->k0_b, t->rt_part, t->shared, s, e, 3106, 0);
    } else if (t->phase == 3) {
        int s = (256 * tid) / nt, e = (256 * (tid + 1)) / nt;
        if (s < e) sgemm3_rows(t->k2_wt, t->k1, t->k2_b, t->k2_out, s, e, 256, 512, 1);
    }
}

static void *ego_worker_fn(void *arg) {
    int tid = (int)(intptr_t)arg;
    int mg = 0;
    for (;;) {
        pthread_mutex_lock(&g_m);
        while (g_gen == mg) pthread_cond_wait(&g_go, &g_m);
        mg = g_gen;
        EgoTask tk = g_task;
        pthread_mutex_unlock(&g_m);
        if (tid < tk.nt) exec_ego_chunk(tid, &tk);
        pthread_mutex_lock(&g_m);
        if (++g_dc == g_nw) pthread_cond_signal(&g_done);
        pthread_mutex_unlock(&g_m);
    }
    return NULL;
}

static void ego_dispatch_phase(int phase, int nt) {
    if (nt <= 1) {
        g_task.phase = phase; g_task.nt = 1;
        exec_ego_chunk(0, &g_task);
        return;
    }
    if (nt > EGO_MAX_W + 1) nt = EGO_MAX_W + 1;
    pthread_mutex_lock(&g_m);
    while (g_nw < nt - 1) {
        pthread_create(&g_t[g_nw], NULL, ego_worker_fn, (void *)(intptr_t)(g_nw + 1));
        g_nw++;
    }
    g_task.phase = phase;
    g_task.nt = nt;
    g_dc = 0;
    g_gen++;
    pthread_cond_broadcast(&g_go);
    pthread_mutex_unlock(&g_m);
    exec_ego_chunk(0, &g_task);
    pthread_mutex_lock(&g_m);
    while (g_dc < g_nw) pthread_cond_wait(&g_done, &g_m);
    pthread_mutex_unlock(&g_m);
}

typedef struct {
    const float *tl_w, *tl_b;         /* [4, 2560], [4] */
    const float *h0_w, *h0_b;         /* [h0_dim, 32], [h0_dim] */
    const float *h2_w, *h2_b;         /* [256, h0_dim], [256] */
    const float *mlp0_w, *mlp0_b;     /* [256, 2561], [256] */
    const float *mlp2_w, *mlp2_b;     /* [42, 256], [42] */
    const float *bp0_w, *bp0_b;       /* [512, 2560], [512] */
    const float *bp2_w, *bp2_b;       /* [256, 512], [256] */
    const float *k0_cat7_w, *k0_b;    /* [512, 3106], [512] */
    const float *k0_var_wt;           /* [512, 13] */
    const float *k0_rt_w;             /* [512, 13] */
    const float *k2_wt, *k2_b;        /* [256, 512], [256] */
    const float *k4_wt, *k4_b;        /* [26, 256], [26] */
    const float *path_at, *path_bt;   /* [12, 12], [12, 12] */
    float v_gate;
    int h0_dim;
    int n_threads;
} EgoWeights;

void ego_head_forward_f32(
    const EgoWeights *w,
    const float *ego_pool, /* [20, 128] */
    const float *kin_pool, /* [160, 16] */
    float v0, float acc,
    const float *eh,       /* [32] */
    const float *rt,       /* [13] */
    float *out_ego,        /* [42] */
    float *out_tl,         /* [4] */
    float *out_path,       /* [3, 12, 2] */
    float *out_cat7        /* [3106] optional (NULL to skip) */
) {
    float cat7[3106];
    float tok[2560];
    float h0_out[256], h_eh[256], bp_mid[512], rt_part[512], shared[512];
    float var13[3 * 13], k1[3 * 512], k2[3 * 256], k4[3 * 26];

    for (int c = 0; c < 128; ++c) {
        float *dst = cat7 + c * 20;
        for (int r = 0; r < 20; ++r) dst[r] = ego_pool[r * 128 + c];
    }
    for (int c = 0; c < 16; ++c) {
        float *dst = tok + c * 160;
        for (int r = 0; r < 160; ++r) dst[r] = kin_pool[r * 16 + c];
    }
    cat7[2560] = v0;
    memcpy(cat7 + 2817, eh, 32 * sizeof(float));
    cat7[2849] = acc / 3.0f;

    sgemv_rows(w->tl_w, cat7, w->tl_b, NULL, out_tl, 0, 4, 2560, 0);
    sgemv_rows(w->h0_w, eh, w->h0_b, NULL, h0_out, 0, w->h0_dim, 32, 1);
    sgemv_rows(w->h2_w, h0_out, w->h2_b, NULL, h_eh, 0, 256, w->h0_dim, 0);

    pthread_mutex_lock(&g_ego_api_mtx);
    g_task.mlp0_w = w->mlp0_w; g_task.mlp0_b = w->mlp0_b; g_task.h_eh = h_eh; g_task.cat6 = cat7;
    g_task.h_out = cat7 + 2561;
    g_task.bp0_w = w->bp0_w; g_task.bp0_b = w->bp0_b; g_task.tok = tok; g_task.bp_mid = bp_mid;
    ego_dispatch_phase(1, w->n_threads);

    sgemv_rows(w->mlp2_w, cat7 + 2561, w->mlp2_b, NULL, out_ego, 0, 42, 256, 0);
    sgemv_rows(w->bp2_w, bp_mid, w->bp2_b, NULL, cat7 + 2850, 0, 256, 512, 1);
    sgemv_rows(w->k0_rt_w, rt, NULL, NULL, rt_part, 0, 512, 13, 0);

    g_task.k0_w = w->k0_cat7_w; g_task.k0_b = w->k0_b; g_task.rt_part = rt_part; g_task.cat7 = cat7;
    g_task.shared = shared;
    ego_dispatch_phase(2, w->n_threads);

    for (int m = 0; m < 3; ++m) {
        const float *tr = out_ego + m * 12;
        float *v = var13 + m * 13;
        for (int j = 0; j < 12; ++j) v[j] = tr[j] / 10.0f;
        v[12] = out_ego[36 + m];
    }
    sgemm3_rows(w->k0_var_wt, var13, shared, k1, 0, 512, 512, 13, 1);

    g_task.k2_wt = w->k2_wt; g_task.k2_b = w->k2_b; g_task.k1 = k1; g_task.k2_out = k2;
    ego_dispatch_phase(3, w->n_threads > 4 ? 4 : w->n_threads);
    pthread_mutex_unlock(&g_ego_api_mtx);

    sgemm3_rows(w->k4_wt, k2, w->k4_b, k4, 0, 26, 26, 256, 0);

    float gate = (v0 >= w->v_gate) ? 1.0f : 0.0f;
    for (int m = 0; m < 3; ++m) {
        const float *tr = out_ego + m * 12;
        const float *km = k4 + m * 26;
        float *pm = out_path + m * 24;
        memcpy(pm, tr, 12 * sizeof(float));
        for (int j = 0; j < 12; ++j) {
            float ta = dot_f32(w->path_at + j * 12, tr, 12);
            float tb = dot_f32(w->path_bt + j * 12, km, 12);
            pm[12 + j] = ta + gate * tb;
        }
    }
    if (out_cat7) memcpy(out_cat7, cat7, 3106 * sizeof(float));
}
"""


class _EgoWeightsC(ctypes.Structure):
    _fields_ = [
        ("tl_w", ctypes.c_void_p), ("tl_b", ctypes.c_void_p),
        ("h0_w", ctypes.c_void_p), ("h0_b", ctypes.c_void_p),
        ("h2_w", ctypes.c_void_p), ("h2_b", ctypes.c_void_p),
        ("mlp0_w", ctypes.c_void_p), ("mlp0_b", ctypes.c_void_p),
        ("mlp2_w", ctypes.c_void_p), ("mlp2_b", ctypes.c_void_p),
        ("bp0_w", ctypes.c_void_p), ("bp0_b", ctypes.c_void_p),
        ("bp2_w", ctypes.c_void_p), ("bp2_b", ctypes.c_void_p),
        ("k0_cat7_w", ctypes.c_void_p), ("k0_b", ctypes.c_void_p),
        ("k0_var_wt", ctypes.c_void_p), ("k0_rt_w", ctypes.c_void_p),
        ("k2_wt", ctypes.c_void_p), ("k2_b", ctypes.c_void_p),
        ("k4_wt", ctypes.c_void_p), ("k4_b", ctypes.c_void_p),
        ("path_at", ctypes.c_void_p), ("path_bt", ctypes.c_void_p),
        ("v_gate", ctypes.c_float),
        ("h0_dim", ctypes.c_int),
        ("n_threads", ctypes.c_int),
    ]


_LIB_LOCK = threading.Lock()
_LIB: Any = False
_PEAK_TLS = threading.local()
_MOD10_LUT = (np.arange(256, dtype=np.uint8) % np.uint8(10))


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB
    if _LIB is not False:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not False:
            return _LIB
        if os.environ.get("METEOR2_FAST_NATIVE", "1") == "0":
            _LIB = None
            return None
        gcc = shutil.which("gcc")
        if gcc is None:
            _LIB = None
            return None
        tag = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir())
        so_path = cache_dir / f"tt_meteor2_fast_host_{tag}.so"
        if not so_path.is_file():
            tmp_c = cache_dir / f"tt_meteor2_fast_host_{tag}_{os.getpid()}_{threading.get_ident()}.c"
            tmp_so = cache_dir / f"tt_meteor2_fast_host_{tag}_{os.getpid()}_{threading.get_ident()}.so"
            try:
                tmp_c.write_text(_C_SOURCE, encoding="utf-8")
                subprocess.run(
                    [gcc, "-O3", "-march=native", "-shared", "-fPIC", "-pthread", str(tmp_c), "-ldl", "-o", str(tmp_so)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_so, so_path)
            except Exception:  # noqa: BLE001 - fall back cleanly to OpenCV / NumPy
                for p in (tmp_c, tmp_so):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                _LIB = None
                return None
            finally:
                try:
                    tmp_c.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.decode_png_rgb8_buf.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.decode_png_rgb8_buf.restype = ctypes.c_int
            lib.decode_png_rgb8_file.argtypes = [
                ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.decode_png_rgb8_file.restype = ctypes.c_int
            lib.s2d_from_canvas_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.s2d_from_canvas_u8.restype = None
            lib.occ_mod10_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.occ_mod10_u8.restype = None
            lib.find_peaks_sparse_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ]
            lib.find_peaks_sparse_f32.restype = ctypes.c_int
            lib.ego_head_forward_f32.argtypes = [
                ctypes.POINTER(_EgoWeightsC),
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.ego_head_forward_f32.restype = None
            _LIB = lib
        except Exception:  # noqa: BLE001
            _LIB = None
        return _LIB


def native_available() -> bool:
    return _load_lib() is not None


def decode_png_rgb8_buf(raw: bytes, *, max_side: int = 8192, dst: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Decode an 8-bit non-interlaced RGB/RGBA PNG from bytes -> RGB uint8 (H, W, 3), or ``None`` to fall back."""
    lib = _load_lib()
    if lib is None or len(raw) < 33:
        return None
    buf = np.frombuffer(raw, np.uint8)
    ow, oh = ctypes.c_int(), ctypes.c_int()
    if dst is not None and dst.dtype == np.uint8 and dst.flags.c_contiguous:
        rc = lib.decode_png_rgb8_buf(buf.ctypes.data, buf.nbytes, dst.ctypes.data, dst.nbytes,
                                     int(max_side), ctypes.byref(ow), ctypes.byref(oh))
        if rc == 0:
            return dst.reshape(-1)[: oh.value * ow.value * 3].reshape(oh.value, ow.value, 3)
        if rc != -5:
            return None
    else:
        rc = lib.decode_png_rgb8_buf(buf.ctypes.data, buf.nbytes, 0, 0,
                                     int(max_side), ctypes.byref(ow), ctypes.byref(oh))
        if rc != -5:
            return None
    w, h = ow.value, oh.value
    if w <= 0 or h <= 0 or w > max_side or h > max_side:
        return None
    out = np.empty((h, w, 3), np.uint8)
    rc = lib.decode_png_rgb8_buf(buf.ctypes.data, buf.nbytes, out.ctypes.data, out.nbytes,
                                 int(max_side), ctypes.byref(ow), ctypes.byref(oh))
    return out if rc == 0 else None


def decode_png_rgb8_file(path: Any, *, max_side: int = 8192, dst: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Read + decode an 8-bit non-interlaced RGB/RGBA PNG file directly into ``dst`` (if large enough) or a new array."""
    lib = _load_lib()
    if lib is None:
        return None
    bpath = os.fsencode(path)
    ow, oh = ctypes.c_int(), ctypes.c_int()
    if dst is not None and dst.dtype == np.uint8 and dst.flags.c_contiguous:
        rc = lib.decode_png_rgb8_file(bpath, dst.ctypes.data, dst.nbytes,
                                      int(max_side), ctypes.byref(ow), ctypes.byref(oh))
        if rc == 0:
            return dst.reshape(-1)[: oh.value * ow.value * 3].reshape(oh.value, ow.value, 3)
        if rc != -5:
            return None
    else:
        rc = lib.decode_png_rgb8_file(bpath, 0, 0, int(max_side), ctypes.byref(ow), ctypes.byref(oh))
        if rc != -5:
            return None
    w, h = ow.value, oh.value
    if w <= 0 or h <= 0 or w > max_side or h > max_side:
        return None
    out = np.empty((h, w, 3), np.uint8)
    rc = lib.decode_png_rgb8_file(bpath, out.ctypes.data, out.nbytes,
                                  int(max_side), ctypes.byref(ow), ctypes.byref(oh))
    return out if rc == 0 else None


def s2d_from_canvas_u8(canvas: np.ndarray, out: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """SSSE3 2x2 space-to-depth of a C-contiguous ``[2H, 2W, 3]`` uint8 canvas -> ``[H, W, 12]`` uint8."""
    lib = _load_lib()
    if lib is None or canvas.ndim != 3 or canvas.shape[2] != 3 or canvas.dtype != np.uint8:
        return None
    h2, w2 = canvas.shape[0], canvas.shape[1]
    if (h2 & 1) or (w2 & 1) or not canvas.flags.c_contiguous:
        return None
    H, W = h2 >> 1, w2 >> 1
    if out is None:
        dst = np.empty((H, W, 12), np.uint8)
    else:
        if out.dtype != np.uint8 or not out.flags.c_contiguous or out.size != H * W * 12:
            return None
        dst = out
    lib.s2d_from_canvas_u8(canvas.ctypes.data, dst.ctypes.data, H, W)
    return dst


def occ_mod10_u8(code: np.ndarray) -> np.ndarray:
    """Exact ``code % np.uint8(10)`` for all uint8 values ``0..255`` (~40x faster than NumPy's scalar uint8 modulo).

    Preserves the exact shape and values of ``code % np.uint8(10)`` while avoiding unnecessary copies when ``code`` is
    a ``(Z, H, W)`` transposed view of a contiguous ``(H, W, Z)`` readback buffer."""
    a = np.asarray(code, np.uint8)
    if a.size == 0:
        return a.copy()
    transposed = False
    if a.flags.c_contiguous:
        src = a
    elif a.ndim == 3 and a.transpose(1, 2, 0).flags.c_contiguous:
        src = a.transpose(1, 2, 0)
        transposed = True
    else:
        src = np.ascontiguousarray(a)
    lib = _load_lib()
    if lib is not None:
        dst = np.empty_like(src)
        lib.occ_mod10_u8(src.ctypes.data, dst.ctypes.data, src.size)
        return dst.transpose(2, 0, 1) if transposed else dst
    try:
        import cv2

        dst = cv2.LUT(src.reshape(-1), _MOD10_LUT).reshape(src.shape)
        return dst.transpose(2, 0, 1) if transposed else dst
    except Exception:  # noqa: BLE001
        return a % np.uint8(10)


def find_peaks_sparse_f32(
    h: np.ndarray, t_lo: float, max_out: int = 4096
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """AVX-512 sparse 5x5 local-maximum candidate scan on contiguous float32 ``(H, W)``.
    Returns ``(cells, vals, mx)`` views (thread-local scratch, consume immediately) or ``None`` for fallback."""
    lib = _load_lib()
    if lib is None or h.ndim != 2 or h.dtype != np.float32 or not h.flags.c_contiguous:
        return None
    cells = getattr(_PEAK_TLS, "cells", None)
    if cells is None or cells.size < max_out:
        _PEAK_TLS.cells = np.empty(max_out, np.int32)
        _PEAK_TLS.vals = np.empty(max_out, np.float32)
        _PEAK_TLS.mx = np.empty(max_out, np.float32)
        cells = _PEAK_TLS.cells
    vals = _PEAK_TLS.vals
    mx = _PEAK_TLS.mx
    n = lib.find_peaks_sparse_f32(
        h.ctypes.data, h.shape[0], h.shape[1], ctypes.c_float(t_lo),
        cells.ctypes.data, vals.ctypes.data, mx.ctypes.data, int(max_out),
    )
    if n < 0:
        return None
    return cells[:n], vals[:n], mx[:n]


class EgoNativeRunner:
    """Single-call native AVX-512 FMA executor for :class:`tt_meteor2.host.ego.EgoHead`."""

    def __init__(self, head: Any, v_gate: float, n_threads: Optional[int] = None) -> None:
        lib = _load_lib()
        if lib is None:
            raise RuntimeError("native host helper unavailable")
        h0_dim = int(head.h0[0].shape[0])
        if not (
            head.tl[0].shape == (4, 2560)
            and head.h0[0].shape == (h0_dim, 32) and 1 <= h0_dim <= 256
            and head.h2[0].shape == (256, h0_dim)
            and head.mlp0[0].shape == (256, 2561)
            and head.mlp2[0].shape == (42, 256)
            and head.bp0[0].shape == (512, 2560)
            and head.bp2[0].shape == (256, 512)
            and head._k0_cat7_t.shape == (512, 3106)
            and head._k0_var.shape == (13, 512)
            and head._k0_rt_t.shape == (512, 13)
            and head.k2[0].shape == (512, 256)
            and head.k4[0].shape == (256, 26)
            and head.path_a.shape == (12, 12)
            and head.path_b.shape == (12, 12)
        ):
            raise ValueError("unexpected EgoHead weight shapes for native runner")
        self._lib = lib
        if n_threads is None:
            # 8 threads matches one CCD / L3 slice on 16-core Ryzen (fastest cold + warm, zero cross-CCD sync).
            env_nt = os.environ.get("METEOR2_EGO_THREADS")
            if env_nt is not None:
                n_threads = max(1, int(env_nt))
            else:
                n_threads = min(8, max(1, (os.cpu_count() or 2) // 2))
        c = lambda a: np.ascontiguousarray(a, np.float32)  # noqa: E731
        self._keep = {
            "tl_w": c(head.tl[0]), "tl_b": c(head.tl[1]),
            "h0_w": c(head.h0[0]), "h0_b": c(head.h0[1]),
            "h2_w": c(head.h2[0]), "h2_b": c(head.h2[1]),
            "mlp0_w": c(head.mlp0[0]), "mlp0_b": c(head.mlp0[1]),
            "mlp2_w": c(head.mlp2[0]), "mlp2_b": c(head.mlp2[1]),
            "bp0_w": c(head.bp0[0]), "bp0_b": c(head.bp0[1]),
            "bp2_w": c(head.bp2[0]), "bp2_b": c(head.bp2[1]),
            "k0_cat7_w": c(head._k0_cat7_t), "k0_b": c(head._k0_b),
            "k0_var_wt": c(head._k0_var.T), "k0_rt_w": c(head._k0_rt_t),
            "k2_wt": c(head.k2[0].T), "k2_b": c(head.k2[1]),
            "k4_wt": c(head.k4[0].T), "k4_b": c(head.k4[1]),
            "path_at": c(head.path_a.T), "path_bt": c(head.path_b.T),
        }
        self._w = _EgoWeightsC(
            **{k: v.ctypes.data for k, v in self._keep.items()},
            v_gate=float(v_gate),
            h0_dim=h0_dim,
            n_threads=int(n_threads),
        )
        self._w_ptr = ctypes.byref(self._w)

    def __call__(
        self, ego_pool: np.ndarray, kin_pool: np.ndarray, v0: float, acc: float,
        eh: np.ndarray, rt: np.ndarray, *, include_kin_in: bool = True,
    ):
        ep = np.ascontiguousarray(ego_pool, np.float32).reshape(20, 128)
        kp = np.ascontiguousarray(kin_pool, np.float32).reshape(160, 16)
        eh_c = np.ascontiguousarray(eh, np.float32).reshape(32)
        rt_c = np.ascontiguousarray(rt, np.float32).reshape(13)
        out_ego = np.empty((1, 42), np.float32)
        out_tl = np.empty((1, 4), np.float32)
        out_path = np.empty((1, 3, 12, 2), np.float32)
        cat7 = np.empty((1, 3106), np.float32) if include_kin_in else None
        self._lib.ego_head_forward_f32(
            self._w_ptr,
            ep.ctypes.data, kp.ctypes.data,
            ctypes.c_float(v0), ctypes.c_float(acc),
            eh_c.ctypes.data, rt_c.ctypes.data,
            out_ego.ctypes.data, out_tl.ctypes.data, out_path.ctypes.data,
            cat7.ctypes.data if cat7 is not None else 0,
        )
        res = {"ego": out_ego, "tl": out_tl, "ego_path_6s": out_path}
        if include_kin_in:
            traj12 = out_ego[:, 0:36].reshape(3, 12)
            score = out_ego[:, 36:39].reshape(3, 1)
            var13 = np.concatenate([traj12 / np.float32(10.0), score], 1)
            kin_in = np.concatenate([np.repeat(cat7, 3, 0), var13, np.repeat(rt_c.reshape(1, 13), 3, 0)], 1)
            res["kin_in"] = kin_in[None]
        return res
