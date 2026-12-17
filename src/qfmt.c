// qfmt.c — universal GGUF quant -> GPU-native repack layer.
#include "qfmt_internal.h"

#if QF_HAVE_SIMD
// The int8/fused-dot helpers need SSE4.1 and SSSE3 (maddubs, cvtepi8_epi16).
// A build made for an older CPU (`make baseline`, -msse2) must not run them,
// so the scalar branches in row_dot_fused take over. KLLM_CPU_NO_SIMD=1
// forces the same path for testing; KLLM_CPU_ISA caps the detected level.
int qf_host_simd(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    if (getenv("KLLM_CPU_NO_SIMD")) return cached = 0;
    cached = qf_isa_at_least(QF_ISA_SSE41);
    return cached;
}

// AVX2 kernels are only entered when the CPU advertises AVX2 + FMA, which is
// the same condition qf_isa_detect() requires for QF_ISA_AVX2.
int qf_host_avx2(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    if (getenv("KLLM_CPU_NO_SIMD")) return cached = 0;
    cached = QF_HAVE_AVX2_KERNEL && qf_isa_at_least(QF_ISA_AVX2);
    return cached;
}

// AVX1 kernel: used only when the host has AVX but not the preferred AVX2
// path. Same guard against forcing SIMD off.
int qf_host_avx1(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    if (getenv("KLLM_CPU_NO_SIMD")) return cached = 0;
    cached = QF_HAVE_AVX1_KERNEL && qf_isa_at_least(QF_ISA_AVX);
    return cached;
}
#endif

int qf_simd_active(void) {
#if QF_HAVE_SIMD
    return qf_host_simd();
#else
    return 0;
#endif
}

// True when the 256-bit kernel is compiled in and the host can run it (and no
// cap/forced-SIMD-off env is set). Reported by test_isa, used by the GEMV
// dispatcher internally.
int qf_avx2_active(void) {
#if QF_HAVE_SIMD && QF_HAVE_AVX2_KERNEL
    return qf_host_avx2();
#else
    return 0;
#endif
}

// True when the AVX1 float-pairing GEMV kernel is compiled in and selected.
// On an AVX2 host this is reported as 0 because the 256-bit kernel wins.
int qf_avx1_active(void) {
#if QF_HAVE_SIMD && QF_HAVE_AVX1_KERNEL
    if (qf_host_avx2()) return 0;
    return qf_host_avx1();
#else
    return 0;
#endif
}

float qf_half2float(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else { uint32_t e = 127 - 15 + 1; while (!(mant & 0x400)) { mant <<= 1; e--; } mant &= 0x3ff; f = sign | (e << 23) | (mant << 13); }
    } else if (exp == 31) f = sign | 0x7f800000u | (mant << 13);
    else f = sign | ((exp + 112) << 23) | (mant << 13);   // fp32 biased exp = fp16 exp - 15 + 127
    float r; memcpy(&r, &f, 4); return r;
}
uint16_t qf_float2half(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0));
    if (e > 15) return (uint16_t)(sign | 0x7c00u);
    if (e < -14) {
        if (e < -24) return (uint16_t)sign;
        uint32_t mant = m | 0x800000u;
        int sh = -14 - e;
        uint32_t sub = mant >> (13 + sh);
        uint32_t rem = mant & ((1u << (13 + sh)) - 1);
        uint32_t half = 1u << (12 + sh);
        if (rem > half || (rem == half && (sub & 1))) sub++;
        return (uint16_t)(sign | sub);
    }
    uint32_t h = sign | ((uint32_t)(e + 15) << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)h;
}

static float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float r; memcpy(&r, &u, 4); return r; }

size_t qf_ggml_block_vals(int t) {
    switch (t) {
        case GG_Q4_0: case GG_Q4_1: case GG_Q8_0: case GG_Q4_K: case GG_Q5_K: return t == GG_Q4_K || t == GG_Q5_K ? 256 : 32;
        case GG_Q6_K: return 256;
        case GG_F32: case GG_F16: case GG_BF16: return 1;
        default: return 0;
    }
}
size_t qf_ggml_block_bytes(int t) {
    switch (t) {
        case GG_F32: return 4; case GG_F16: return 2; case GG_BF16: return 2;
        case GG_Q4_0: return 18; case GG_Q4_1: return 20; case GG_Q8_0: return 34;
        case GG_Q4_K: return 144; case GG_Q5_K: return 176; case GG_Q6_K: return 210;
        default: return 0;
    }
}
int qf_ggml_is_matrix_type(int t) {
    return t == GG_Q4_0 || t == GG_Q4_1 || t == GG_Q8_0 || t == GG_Q4_K || t == GG_Q5_K || t == GG_Q6_K
        || t == GG_F32 || t == GG_F16 || t == GG_BF16;
}
const char *qf_name(qfmt_t f) {
    switch (f) {
        case QF_Q4: return "Q4_0"; case QF_Q4K: return "Q4_K"; case QF_Q5K: return "Q5_K";
        case QF_Q6K: return "Q6_K"; case QF_Q8: return "Q8_0"; case QF_F32: return "F32";
        default: return "?";
    }
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (uint8_t)((q[j+4] & 0xF) | ((q[j-4] >> 6) << 4));
           *m = (uint8_t)((q[j+4] >>  4) | ((q[j  ] >> 6) << 4)); }
}

// Row banding: a tensor is converted `r0` rows at a time so the source rows
// can be read straight from a file mapping and released page by page (see
// qf_repack).  Internally the SIMD helpers take an explicit first row; the
// band pointers `src` already start at that row.
#if QF_HAVE_SIMD
// Bit-unpacking is memory-bound on small cores (a single-core memset is only
// a few hundred MB/s on the reference i3-3217U), so the scalar K-quant loops
// run at 0.26-0.45 GB of weights/s while the pure-memcpy Q4_0 path does 3.4.
// These helpers do the same nibble/6-bit expansion 16 values at a time with
// SSE2.  Output is byte-identical to the scalar code: verified on every
// quantized tensor of the 0.8B (159) and 4B (249) Q4_K_M models.
static QF_SSE41 void qf_repack_q4k_simd(QTensor *t, int r0, int rows, const uint8_t *src) {
    const int K = t->K, nsb = K / 256;
    const size_t rowb = (size_t)(K / 256) * 144;
    const __m128i m0f = _mm_set1_epi8(0x0f), mf0 = _mm_set1_epi8((char)0xf0);
    for (int r = r0; r < r0 + rows; r++) {
        const uint8_t *row = src + (size_t)(r - r0) * rowb;
        for (int blk_i = 0; blk_i < K / 256; blk_i++) {
            const uint8_t *b = row + (size_t)blk_i * 144;
            float d = qf_half2float(*(const uint16_t*)(b));
            float dmin = qf_half2float(*(const uint16_t*)(b + 2));
            const uint8_t *sc8 = b + 4, *qs = b + 16;
            t->kdf[(size_t)r*nsb + blk_i] = d;
            t->kdmf[(size_t)r*nsb + blk_i] = dmin;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2*j,   sc8, &sc0, &m0);
                get_scale_min_k4(2*j+1, sc8, &sc1, &m1);
                size_t b0 = (size_t)r*t->nb + blk_i*8 + 2*j;
                t->ksc[b0] = (int8_t)sc0; t->ksc[b0 + 1] = (int8_t)sc1;
                t->km[b0]  = (int8_t)m0;  t->km[b0 + 1]  = (int8_t)m1;
                t->sc[b0]     = qf_float2half(d * sc0);  t->mn[b0]     = qf_float2half(-dmin * m0);
                t->sc[b0 + 1] = qf_float2half(d * sc1);  t->mn[b0 + 1] = qf_float2half(-dmin * m1);
                uint8_t *o0 = t->q + b0 * 16, *o1 = o0 + 16;
                __m128i a = _mm_loadu_si128((const __m128i*)(qs + 32*j));
                __m128i c = _mm_loadu_si128((const __m128i*)(qs + 32*j + 16));
                __m128i x0 = _mm_or_si128(_mm_and_si128(a, m0f),
                                          _mm_slli_epi16(_mm_and_si128(c, m0f), 4));
                __m128i x1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), m0f),
                                          _mm_and_si128(c, mf0));
                _mm_storeu_si128((__m128i*)o0, x0);
                _mm_storeu_si128((__m128i*)o1, x1);
            }
        }
    }
}

static QF_SSE41 void qf_repack_q5k_simd(QTensor *t, int r0, int rows, const uint8_t *src) {
    const int K = t->K, nsb = K / 256;
    const size_t rowb = (size_t)(K / 256) * 176;
    const __m128i m0f = _mm_set1_epi8(0x0f), sixteen = _mm_set1_epi8(16), zero = _mm_setzero_si128();
    for (int r = r0; r < r0 + rows; r++) {
        const uint8_t *row = src + (size_t)(r - r0) * rowb;
        for (int blk_i = 0; blk_i < K / 256; blk_i++) {
            const uint8_t *b = row + (size_t)blk_i * 176;
            float d = qf_half2float(*(const uint16_t*)(b));
            float dmin = qf_half2float(*(const uint16_t*)(b + 2));
            const uint8_t *sc8 = b + 4, *qh = b + 16, *qs = b + 48;
            t->kdf[(size_t)r*nsb + blk_i] = d;
            t->kdmf[(size_t)r*nsb + blk_i] = dmin;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2*j,   sc8, &sc0, &m0);
                get_scale_min_k4(2*j+1, sc8, &sc1, &m1);
                size_t b0 = (size_t)r*t->nb + blk_i*8 + 2*j;
                t->ksc[b0] = (int8_t)sc0; t->ksc[b0 + 1] = (int8_t)sc1;
                t->km[b0]  = (int8_t)m0;  t->km[b0 + 1]  = (int8_t)m1;
                t->sc[b0]     = qf_float2half(d * sc0);  t->mn[b0]     = qf_float2half(-dmin * m0);
                t->sc[b0 + 1] = qf_float2half(d * sc1);  t->mn[b0 + 1] = qf_float2half(-dmin * m1);
                uint8_t *o0 = t->q + (size_t)r*K + (size_t)(blk_i*8 + 2*j)*32;
                uint8_t *o1 = o0 + 32;
                __m128i bit1 = _mm_set1_epi8((char)(1u << (2*j)));
                __m128i bit2 = _mm_set1_epi8((char)(2u << (2*j)));
                for (int i = 0; i < 32; i += 16) {
                    __m128i lo = _mm_loadu_si128((const __m128i*)(qs + 32*j + i));
                    __m128i hi = _mm_loadu_si128((const __m128i*)(qh + i));
                    __m128i c1 = _mm_cmpeq_epi8(_mm_and_si128(hi, bit1), zero);
                    __m128i c2 = _mm_cmpeq_epi8(_mm_and_si128(hi, bit2), zero);
                    __m128i x0 = _mm_or_si128(_mm_and_si128(lo, m0f),
                                              _mm_andnot_si128(c1, sixteen));
                    __m128i x1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(lo, 4), m0f),
                                              _mm_andnot_si128(c2, sixteen));
                    _mm_storeu_si128((__m128i*)(o0 + i), x0);
                    _mm_storeu_si128((__m128i*)(o1 + i), x1);
                }
            }
        }
    }
}

static QF_SSE41 void qf_repack_q6k_simd(QTensor *t, int r0, int rows, const uint8_t *src) {
    const int K = t->K, nsb = K / 256;
    const size_t rowb = (size_t)(K / 256) * 210;
    const __m128i m0f = _mm_set1_epi8(0x0f), m03 = _mm_set1_epi8(3), c32 = _mm_set1_epi8(32);
    for (int r = r0; r < r0 + rows; r++) {
        const uint8_t *row = src + (size_t)(r - r0) * rowb;
        for (int blk_i = 0; blk_i < K / 256; blk_i++) {
            const uint8_t *b = row + (size_t)blk_i * 210;
            float d = qf_half2float(*(const uint16_t*)(b + 208));
            t->kdf[(size_t)r*nsb + blk_i] = d;
            for (int n = 0; n < 2; n++) {
                const uint8_t *ql = b + 64*n;
                const uint8_t *qh = b + 128 + 32*n;
                const int8_t  *scp = (const int8_t*)(b + 192 + 8*n);
                int8_t *out = (int8_t*)(t->q + (size_t)r*K + blk_i*256 + 128*n);
                for (int g = 0; g < 8; g++) {
                    t->ksc[(size_t)r*t->nb + blk_i*16 + 8*n + g] = scp[g];
                    t->sc[(size_t)r*t->nb + blk_i*16 + 8*n + g] = qf_float2half(d * (float)scp[g]);
                }
                for (int l = 0; l < 32; l += 16) {
                    __m128i a  = _mm_loadu_si128((const __m128i*)(ql + l));
                    __m128i bb = _mm_loadu_si128((const __m128i*)(ql + l + 32));
                    __m128i c  = _mm_loadu_si128((const __m128i*)(qh + l));
                    __m128i alo = _mm_and_si128(a, m0f),  blo = _mm_and_si128(bb, m0f);
                    __m128i ahi = _mm_and_si128(_mm_srli_epi16(a, 4), m0f);
                    __m128i bhi = _mm_and_si128(_mm_srli_epi16(bb, 4), m0f);
                    __m128i h1 = _mm_and_si128(c, m03);
                    __m128i h2 = _mm_and_si128(_mm_srli_epi16(c, 2), m03);
                    __m128i h3 = _mm_and_si128(_mm_srli_epi16(c, 4), m03);
                    __m128i h4 = _mm_and_si128(_mm_srli_epi16(c, 6), m03);
                    __m128i q1 = _mm_sub_epi8(_mm_or_si128(alo, _mm_slli_epi16(h1, 4)), c32);
                    __m128i q2 = _mm_sub_epi8(_mm_or_si128(blo, _mm_slli_epi16(h2, 4)), c32);
                    __m128i q3 = _mm_sub_epi8(_mm_or_si128(ahi, _mm_slli_epi16(h3, 4)), c32);
                    __m128i q4 = _mm_sub_epi8(_mm_or_si128(bhi, _mm_slli_epi16(h4, 4)), c32);
                    _mm_storeu_si128((__m128i*)(out + l),      q1);
                    _mm_storeu_si128((__m128i*)(out + l + 32), q2);
                    _mm_storeu_si128((__m128i*)(out + l + 64), q3);
                    _mm_storeu_si128((__m128i*)(out + l + 96), q4);
                }
            }
        }
    }
}
#endif

// Every repacked tensor is ONE allocation: row scales first (fp16, nb per
// row), optionally the negated scales, then the quants.  The fields `sc`/`mn`/
// `q` point into that block and `raw` keeps the malloc base.  Slicing a tensor
// into independent owners (mat_split) therefore needs no shared-ownership
// tricks: each half is a new one-allocation tensor.
// Rows converted per band, rounded up to whole scale groups (QF_PAD rows).
// KLLM_REPACK_BAND overrides it; 0 converts each tensor in one piece.
// Bytes per row in the internal packed layout (mirrors the format table in
// qf_repack).
size_t qf_row_bytes(const QTensor *t) {
    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) return (size_t)t->nb * 16;
    if (t->fmt == QF_Q5K || t->fmt == QF_Q6K || t->fmt == QF_Q8) return (size_t)t->K;
    return 0;
}

static int qf_band_rows(void) {
    const char *e = getenv("KLLM_REPACK_BAND");
    int n = e && *e ? atoi(e) : 64;
    if (n < 0) n = 0;
    const int pad = QF_PAD;   // rows per scale group, not a bit count
    if (n % pad) n = (n + pad - 1) / pad * pad;
    return n;
}

// File mappings this process loads models from.  qf_repack may be called with
// a heap buffer or mapping by tests and helpers; only a band that lies wholly
// inside a registered mapping is released.
static const uint8_t *g_map[8]; static size_t g_map_len[8]; static int g_nmap;

void qf_mapped_note(const void *p, size_t len) {
    if (!p || !len || g_nmap == 8) return;
    g_map[g_nmap] = p; g_map_len[g_nmap++] = len;
}

// Resident part of the source, page by page: consumed bands are made
// non-resident (MADV_DONTNEED keeps the mapping valid and drops only the
// physical pages, which the page cache refills on the next read).  Written
// with explicit ints so the end arithmetic cannot overflow.
static void qf_drop_band(const uint8_t *src, size_t rowb, int r0, int rows) {
    static long pg = -1;
    if (pg < 0) pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return;
    const uintptr_t a0 = (uintptr_t)src, b0 = (uintptr_t)(src + (size_t)(r0 + rows) * rowb);
    int mapped = 0;
    for (int i = 0; i < g_nmap; i++)
        if (a0 >= (uintptr_t)g_map[i] && b0 <= (uintptr_t)g_map[i] + g_map_len[i]) mapped = 1;
    if (!mapped) return;
    const uintptr_t a = a0 + (uintptr_t)((size_t)r0 * rowb);
    const uintptr_t b = a0 + (uintptr_t)((size_t)(r0 + rows) * rowb);
    const uintptr_t pa = a + (uintptr_t)((uintptr_t)pg - 1) - (a + (uintptr_t)((uintptr_t)pg - 1)) % (uintptr_t)pg;
    const uintptr_t pb = b - b % (uintptr_t)pg;
    if (pb > pa && pb - pa < (uintptr_t)1 << 40) madvise((void *)pa, (size_t)(pb - pa), MADV_DONTNEED);
}

static int qf_convert_rows(QTensor *t, int type, const uint8_t *src, int r0, int M, int K,
                           size_t rowb);

int qf_repack(QTensor *t, int type, const uint8_t *src, int M, int K) {
    memset(t, 0, sizeof(*t));
    t->M = M; t->K = K;
    t->Mp = (M + QF_PAD - 1) / QF_PAD * QF_PAD;
    if (!qf_ggml_is_matrix_type(type)) { fprintf(stderr, "qf: unsupported ggml type %d\n", type); return -1; }
    size_t bv = qf_ggml_block_vals(type);
    if (K % (int)bv) { fprintf(stderr, "qf: K=%d not multiple of block %zu\n", K, bv); return -1; }

    if (type == GG_F32 || type == GG_F16 || type == GG_BF16) {
        t->fmt = QF_F32;
        t->f32 = calloc((size_t)t->Mp * K, 4);
        if (!t->f32) return -1;
        t->raw = t->f32;
        for (size_t i = 0; i < (size_t)M * K; i++) {
            if (type == GG_F32) memcpy(&t->f32[i], src + i * 4, 4);
            else if (type == GG_F16) t->f32[i] = qf_half2float(((const uint16_t*)src)[i]);
            else t->f32[i] = bf16_to_f32(((const uint16_t*)src)[i]);
        }
        return 0;
    }

    // Sizes per format: scales per row, quant bytes per row, whether the
    // format also stores negated scales, and the source row stride.
    size_t sc_bytes = 0, q_bytes = 0, rowb = 0;
    int has_mn = 0;
    if (type == GG_Q4_0)      { t->fmt = QF_Q4;  t->nb = K / 32; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * t->nb * 16; rowb = (size_t)t->nb * 18; }
    else if (type == GG_Q4_1) { t->fmt = QF_Q4K; t->nb = K / 32; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * t->nb * 16; rowb = (size_t)t->nb * 20; has_mn = 1; }
    else if (type == GG_Q8_0) { t->fmt = QF_Q8;  t->nb = K / 32; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * K;       rowb = (size_t)t->nb * 34; }
    else if (type == GG_Q4_K) { t->fmt = QF_Q4K; t->nb = K / 32; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * t->nb * 16; rowb = (size_t)(K / 256) * 144; has_mn = 1; }
    else if (type == GG_Q5_K) { t->fmt = QF_Q5K; t->nb = K / 32; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * K;       rowb = (size_t)(K / 256) * 176; has_mn = 1; }
    else if (type == GG_Q6_K) { t->fmt = QF_Q6K; t->nb = K / 16; sc_bytes = (size_t)t->Mp * t->nb * 2; q_bytes = (size_t)t->Mp * K;       rowb = (size_t)(K / 256) * 210; }
    else return -1;

    size_t total = sc_bytes + (has_mn ? sc_bytes : 0) + q_bytes;
    // 64-byte alignment: one cache line, and enough for AVX2/AVX-512 loads
    // that a future kernel may use without straddling a line. Scale tables
    // come first and are sized in whole 64-byte multiples for the model
    // dimensions, so t->q lands on the same 64-byte boundary.
    void *mem = NULL;
    size_t need = total ? total : 1;
    if (posix_memalign(&mem, 64, need)) return -1;
    memset(mem, 0, need);
    uint8_t *blk = mem;
    t->raw = blk;
    t->sc = (uint16_t *)blk;
    t->mn = has_mn ? (uint16_t *)(blk + sc_bytes) : NULL;
    t->q  = blk + sc_bytes + (has_mn ? sc_bytes : 0);

    // CPU-only integer-scale tables. The CPU dot accumulates int32 per 256
    // values and applies one float scale there, so it needs the *original*
    // integer subscales and the per-256 d/dmin, which the GPU fp16 repack has
    // already folded away. Kept in one block; the GPU path never reads it.
    // K-quants and Q6_K have K a multiple of 256, so the int8 table is a
    // whole number of 4-byte words and kdf stays 4-byte aligned.
    if (type != GG_Q4_1 && (t->fmt == QF_Q4K || t->fmt == QF_Q5K || t->fmt == QF_Q6K)) {
        const size_t nsb = (size_t)(K / 256);
        const size_t kb = (size_t)t->Mp * t->nb;
        const size_t kdsz = (size_t)t->Mp * nsb * 4;
        const int has_min = (t->fmt == QF_Q4K || t->fmt == QF_Q5K);
        const size_t ktotal = kb * (has_min ? 2 : 1) + kdsz * (has_min ? 2 : 1);
        void *km = NULL;
        if (posix_memalign(&km, 64, ktotal ? ktotal : 1)) { qf_free(t); return -1; }
        memset(km, 0, ktotal ? ktotal : 1);
        t->kraw = km;
        t->ksc  = (int8_t *)km;
        t->km   = has_min ? (int8_t *)km + kb : NULL;
        t->kdf  = (float *)((uint8_t *)km + kb * (has_min ? 2 : 1));
        t->kdmf = has_min ? (float *)((uint8_t *)km + kb * 2 + kdsz) : NULL;
    }

    // Convert in bands so the peak covers one band of source rows, not the
    // whole tensor on top of the whole file (see qf_convert_rows).
    int band = qf_band_rows();
    if (band > 0 && band < QF_PAD) band = QF_PAD;
    if (band <= 0 || M <= band) {
        if (qf_convert_rows(t, type, src, 0, M, K, rowb)) { qf_free(t); return -1; }
        return 0;
    }
    for (int r0 = 0; r0 < M; r0 += band) {
        int rows = M - r0 < band ? M - r0 : band;
        if (qf_convert_rows(t, type, src + (size_t)r0 * rowb, r0, rows, K, rowb)) return -1;
        qf_drop_band(src, rowb, r0, rows);
    }
    return 0;
}

// Convert source rows [r0, r0+rows) of `t`; loops index the output from r0.
static int qf_convert_rows(QTensor *t, int type, const uint8_t *src, int r0, int M, int K,
                           size_t rowb) {
    if (type == GG_Q4_0) {
        for (int r = r0, rn = r0 + M; r < rn; r++) {
            const uint8_t *row = src + (size_t)(r - r0) * rowb;
            for (int b = 0; b < t->nb; b++) {
                t->sc[(size_t)r * t->nb + b] = *(const uint16_t*)(row + b*18);
                memcpy(t->q + ((size_t)r * t->nb + b) * 16, row + b*18 + 2, 16);
            }
        }
        return 0;
    }

    if (type == GG_Q4_1) {
        for (int r = r0, rn = r0 + M; r < rn; r++) {
            const uint8_t *row = src + (size_t)(r - r0) * rowb;
            for (int b = 0; b < t->nb; b++) {
                t->sc[(size_t)r * t->nb + b] = *(const uint16_t *)(row + b * 20);
                t->mn[(size_t)r * t->nb + b] = *(const uint16_t *)(row + b * 20 + 2);
                memcpy(t->q + ((size_t)r * t->nb + b) * 16, row + b * 20 + 4, 16);
            }
        }
        return 0;
    }

    if (type == GG_Q8_0) {
        for (int r = r0, rn = r0 + M; r < rn; r++) {
            const uint8_t *row = src + (size_t)(r - r0) * rowb;
            for (int b = 0; b < t->nb; b++) {
                t->sc[(size_t)r * t->nb + b] = *(const uint16_t*)(row + b*34);
                memcpy(t->q + (size_t)r * K + b*32, row + b*34 + 2, 32);
            }
        }
        return 0;
    }

    if (type == GG_Q4_K) {
#if QF_HAVE_SIMD
        if (qf_host_simd()) { qf_repack_q4k_simd(t, r0, M, src); return 0; }
#endif
        for (int r = r0, rn = r0 + M; r < rn; r++) {
            const uint8_t *row = src + (size_t)(r - r0) * rowb;
            for (int blk_i = 0; blk_i < K / 256; blk_i++) {
                const uint8_t *b = row + (size_t)blk_i * 144;
                float d = qf_half2float(*(const uint16_t*)(b));
                float dmin = qf_half2float(*(const uint16_t*)(b + 2));
                const uint8_t *sc8 = b + 4, *qs = b + 16;
                t->kdf[(size_t)r*(K/256) + blk_i] = d;
                t->kdmf[(size_t)r*(K/256) + blk_i] = dmin;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2*j,   sc8, &sc0, &m0);
                    get_scale_min_k4(2*j+1, sc8, &sc1, &m1);
                    int b0 = blk_i*8 + 2*j, b1 = b0 + 1;
                    t->ksc[(size_t)r*t->nb + b0] = (int8_t)sc0;
                    t->ksc[(size_t)r*t->nb + b1] = (int8_t)sc1;
                    t->km[(size_t)r*t->nb + b0] = (int8_t)m0;
                    t->km[(size_t)r*t->nb + b1] = (int8_t)m1;
                    t->sc[(size_t)r*t->nb + b0] = qf_float2half(d * sc0);  t->mn[(size_t)r*t->nb + b0] = qf_float2half(-dmin * m0);
                    t->sc[(size_t)r*t->nb + b1] = qf_float2half(d * sc1);  t->mn[(size_t)r*t->nb + b1] = qf_float2half(-dmin * m1);
                    uint8_t *o0 = t->q + ((size_t)r*t->nb + b0) * 16;
                    uint8_t *o1 = t->q + ((size_t)r*t->nb + b1) * 16;
                    for (int i = 0; i < 16; i++) {
                        uint8_t lo = qs[32*j + i], hi = qs[32*j + i + 16];
                        o0[i] = (uint8_t)((lo & 0xf) | ((hi & 0xf) << 4));
                        o1[i] = (uint8_t)((lo >> 4)  | ((hi >> 4)  << 4));
                    }
                }
            }
        }
        return 0;
    }

    if (type == GG_Q5_K) {
#if QF_HAVE_SIMD
        if (qf_host_simd()) { qf_repack_q5k_simd(t, r0, M, src); return 0; }
#endif
        for (int r = r0, rn = r0 + M; r < rn; r++) {
            const uint8_t *row = src + (size_t)(r - r0) * rowb;
            for (int blk_i = 0; blk_i < K / 256; blk_i++) {
                const uint8_t *b = row + (size_t)blk_i * 176;
                float d = qf_half2float(*(const uint16_t*)(b));
                float dmin = qf_half2float(*(const uint16_t*)(b + 2));
                const uint8_t *sc8 = b + 4, *qh = b + 16, *qs = b + 48;
                t->kdf[(size_t)r*(K/256) + blk_i] = d;
                t->kdmf[(size_t)r*(K/256) + blk_i] = dmin;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2*j,   sc8, &sc0, &m0);
                    get_scale_min_k4(2*j+1, sc8, &sc1, &m1);
                    int b0 = blk_i*8 + 2*j, b1 = b0 + 1;
                    t->ksc[(size_t)r*t->nb + b0] = (int8_t)sc0;
                    t->ksc[(size_t)r*t->nb + b1] = (int8_t)sc1;
                    t->km[(size_t)r*t->nb + b0] = (int8_t)m0;
                    t->km[(size_t)r*t->nb + b1] = (int8_t)m1;
                    t->sc[(size_t)r*t->nb + b0] = qf_float2half(d * sc0);  t->mn[(size_t)r*t->nb + b0] = qf_float2half(-dmin * m0);
                    t->sc[(size_t)r*t->nb + b1] = qf_float2half(d * sc1);  t->mn[(size_t)r*t->nb + b1] = qf_float2half(-dmin * m1);
                    uint8_t u1 = (uint8_t)(1u << (2*j)), u2 = (uint8_t)(2u << (2*j));
                    // Q5_K expands to one u8 per weight: each 32-value block
                    // occupies 32 bytes (unlike Q4_K's nibble-packed 16).
                    uint8_t *o0 = t->q + (size_t)r*K + (size_t)b0*32;
                    uint8_t *o1 = t->q + (size_t)r*K + (size_t)b1*32;
                    for (int i = 0; i < 32; i++) {
                        uint8_t lo = qs[32*j + i], hi = qh[i];   // qh is reused for all four 64-value chunks
                        o0[i] = (uint8_t)((lo & 0xf) + ((hi & u1) ? 16 : 0));
                        o1[i] = (uint8_t)((lo >> 4)  + ((hi & u2) ? 16 : 0));
                    }
                }
            }
        }
        return 0;
    }

    // Q6_K
#if QF_HAVE_SIMD
    if (qf_host_simd()) { qf_repack_q6k_simd(t, r0, M, src); return 0; }
#endif
    for (int r = r0, rn = r0 + M; r < rn; r++) {
        const uint8_t *row = src + (size_t)(r - r0) * rowb;
        for (int blk_i = 0; blk_i < K / 256; blk_i++) {
            const uint8_t *b = row + (size_t)blk_i * 210;
            float d = qf_half2float(*(const uint16_t*)(b + 208));
            t->kdf[(size_t)r*(K/256) + blk_i] = d;
            for (int n = 0; n < 2; n++) {
                const uint8_t *ql = b + 64*n;
                const uint8_t *qh = b + 128 + 32*n;
                const int8_t  *scp = (const int8_t*)(b + 192 + 8*n);
                int8_t *out = (int8_t*)(t->q + (size_t)r*K + blk_i*256 + 128*n);
                for (int g = 0; g < 8; g++) {
                    t->ksc[(size_t)r*t->nb + blk_i*16 + 8*n + g] = scp[g];
                    t->sc[(size_t)r*t->nb + blk_i*16 + 8*n + g] = qf_float2half(d * (float)scp[g]);
                }
                for (int l = 0; l < 32; l++) {
                    int q1 = (int)((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l+32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    out[l] = (int8_t)q1; out[l+32] = (int8_t)q2;
                    out[l+64] = (int8_t)q3; out[l+96] = (int8_t)q4;
                }
            }
        }
    }
    return 0;
}


void qf_free(QTensor *t) {
    // One allocation per tensor: the packed block (`raw`, holding sc/mn/q) and
    // the fp32 scale cache (`scf`, holding scf/mnf).  Dense tensors own f32.
    if (t->raw) free(t->raw);
    if (t->scf) free(t->scf);
    if (t->kraw) free(t->kraw);
    // Dense tensors alias f32 with raw (single allocation); only free f32
    // separately when it is genuinely a different block.
    if (t->f32 && t->f32 != t->raw) free(t->f32);
    if (t->f32_il) free(t->f32_il);
    if (t->raw_il) free(t->raw_il);
    memset(t, 0, sizeof(*t));
}

void qf_row_f32(const QTensor *t, int row, float *out) {
    int K = t->K;
    if (t->fmt == QF_F32) { memcpy(out, t->f32 + (size_t)row * K, (size_t)K * 4); return; }
    const uint16_t *sh = t->sc + (size_t)row * t->nb;
    const uint16_t *mh = t->mn ? t->mn + (size_t)row * t->nb : NULL;
    if (t->fmt == QF_Q4) {
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
        for (int b = 0; b < t->nb; b++) {
            float s = qf_half2float(sh[b]);
            for (int i = 0; i < 16; i++) {
                out[b*32 + i]      = s * ((int)(q[b*16 + i] & 0xf) - 8);
                out[b*32 + i + 16] = s * ((int)(q[b*16 + i] >> 4) - 8);
            }
        }
    } else if (t->fmt == QF_Q4K || t->fmt == QF_Q5K) {
        if (t->fmt == QF_Q4K) {
            const uint8_t *q = t->q + (size_t)row * t->nb * 16;
            for (int b = 0; b < t->nb; b++) {
                float s = qf_half2float(sh[b]), m = qf_half2float(mh[b]);
                for (int i = 0; i < 16; i++) {
                    out[b*32 + i]      = s * (int)(q[b*16 + i] & 0xf) + m;
                    out[b*32 + i + 16] = s * (int)(q[b*16 + i] >> 4) + m;
                }
            }
        } else {
            const uint8_t *q = t->q + (size_t)row * K;
            for (int i = 0; i < K; i++)
                out[i] = qf_half2float(sh[i/32]) * (int)q[i] + qf_half2float(mh[i/32]);
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int i = 0; i < K; i++) out[i] = qf_half2float(sh[i/16]) * (float)q[i];
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int i = 0; i < K; i++) out[i] = qf_half2float(sh[i/32]) * (float)q[i];
    }
}

// Requantise an internal tensor into QF_Q4. The source can be any format with a
// row decoder (qf_row_f32); the destination uses the same layout as a repacked
// Q4_0: one fp16 scale per 32 values and 16 packed bytes per block (byte j holds
// value j in the low nibble and value j+16 in the high nibble, both biased by 8).
int qf_requant_q4(QTensor *dst, const QTensor *src) {
    if (!dst || !src || src->K % 32) return -1;
    memset(dst, 0, sizeof *dst);
    dst->fmt = QF_Q4;
    dst->M = src->M; dst->K = src->K;
    dst->Mp = (src->M + QF_PAD - 1) / QF_PAD * QF_PAD;
    dst->nb = src->K / 32;
    size_t scb = (size_t)dst->Mp * dst->nb * 2;
    size_t qb  = (size_t)dst->Mp * dst->nb * 16;
    // One allocation per tensor, the same convention as qf_repack, so qf_free
    // releases everything through `raw`.
    uint8_t *blk = calloc(scb + qb, 1);
    float *row = malloc((size_t)src->K * 4);
    if (!blk || !row) { free(blk); free(row); return -1; }
    dst->raw = blk;
    dst->sc = (uint16_t *)blk;
    dst->q  = blk + scb;
    for (int r = 0; r < src->M; r++) {
        qf_row_f32(src, r, row);
        for (int b = 0; b < dst->nb; b++) {
            const float *x = row + (size_t)b * 32;
            // Q4_0's own scheme: d = (element with the largest magnitude) / -8,
            // then q = round(x/d) clipped to [-8, 7]. Using the signed d keeps
            // all 16 levels instead of a symmetric +-7 range.
            float amax = 0; int imax = 0;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(x[i]);
                if (a > amax) { amax = a; imax = i; }
            }
            float sd = amax > 0 ? -x[imax] / 8.0f : 0.0f;
            dst->sc[(size_t)r * dst->nb + b] = qf_float2half(sd);
            uint8_t *byte = dst->q + ((size_t)r * dst->nb + b) * 16;
            for (int i = 0; i < 16; i++) {
                int lo = sd != 0 ? (int)lrintf(x[i] / sd) : 0;
                int hi = sd != 0 ? (int)lrintf(x[i + 16] / sd) : 0;
                if (lo < -8) lo = -8; else if (lo > 7) lo = 7;
                if (hi < -8) hi = -8; else if (hi > 7) hi = 7;
                byte[i] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        }
    }
    free(row);
    return 0;
}
