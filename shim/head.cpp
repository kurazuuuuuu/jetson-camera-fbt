// The attention head of RTMPose body26 on one CPU core.
//
// The NVDLA cannot multiply two computed matrices, so its engine ends before this part. Weights
// are half floats; sums run in half precision over CHUNK products at a time and are then added up
// in single precision, which keeps rounding well below what matters for the peak position.
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <new>
#include <vector>

namespace {
using Vec = std::vector<float>;
using Half = __fp16;

constexpr int K = 26, D = 256, S = 128, E = 512;  // keypoints, features, query size, value size
constexpr int UV = 2 * E + S;
constexpr int OUT = 23, CHUNK = 16, PANEL = 32;
// Body, then big toe, small toe and heel of the left and of the right foot, as Halpe-26 indices.
constexpr int ORDER[OUT] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 22, 24, 21, 23, 25};

// k x m weights in panels of 32 columns.
struct Matrix {
    std::vector<Half> p;
    void set(const Vec& w, int k, int m) {
        p.assign(static_cast<size_t>((m + PANEL - 1) / PANEL) * PANEL * k, 0);
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < k; ++i) p[(j / PANEL) * PANEL * k + i * PANEL + j % PANEL] = w[i * m + j];
    }
};

// y[n x m] = x[n x k] * w, four rows by one panel at a time.
void multiply(const float* x, int n, int k, const Half* w, int m, float* y) {
    static thread_local std::vector<Half> xh;
    xh.resize(static_cast<size_t>(n) * k);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = x[i];
    for (int j = 0; j < m; j += PANEL) {
        for (int r = 0; r < n; r += 4) {
            const int rows = std::min(4, n - r);
            const Half* row[4];
            for (int q = 0; q < 4; ++q) row[q] = &xh[static_cast<size_t>(q < rows ? r + q : r) * k];
            float sum[4][PANEL] = {};
            const Half* wp = w + static_cast<size_t>(j) * k;
            for (int from = 0; from < k; from += CHUNK) {
                const int to = std::min(from + CHUNK, k);
                const float16x8_t z = vdupq_n_f16(0);
                float16x8_t a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z;
                float16x8_t c0 = z, c1 = z, c2 = z, c3 = z, d0 = z, d1 = z, d2 = z, d3 = z;
                for (int i = from; i < to; ++i, wp += PANEL) {
                    const float16x8_t w0 = vld1q_f16(wp), w1 = vld1q_f16(wp + 8);
                    const float16x8_t w2 = vld1q_f16(wp + 16), w3 = vld1q_f16(wp + 24);
#define ROW(s, q)                                                     \
    {                                                                 \
        const float16x8_t v = vdupq_n_f16(row[q][i]);                 \
        s##0 = vfmaq_f16(s##0, w0, v), s##1 = vfmaq_f16(s##1, w1, v); \
        s##2 = vfmaq_f16(s##2, w2, v), s##3 = vfmaq_f16(s##3, w3, v); \
    }
                    ROW(a, 0) ROW(b, 1) ROW(c, 2) ROW(d, 3)
#undef ROW
                }
                const float16x8_t part[4][4] = {{a0, a1, a2, a3}, {b0, b1, b2, b3}, {c0, c1, c2, c3}, {d0, d1, d2, d3}};
                for (int q = 0; q < rows; ++q)
                    for (int c = 0; c < 4; ++c) {
                        float* s = sum[q] + 8 * c;
                        vst1q_f32(s, vaddq_f32(vld1q_f32(s), vcvt_f32_f16(vget_low_f16(part[q][c]))));
                        vst1q_f32(s + 4, vaddq_f32(vld1q_f32(s + 4), vcvt_high_f32_f16(part[q][c])));
                    }
            }
            for (int q = 0; q < rows; ++q)
                std::memcpy(y + static_cast<size_t>(r + q) * m + j, sum[q], sizeof(float) * std::min(PANEL, m - j));
        }
    }
}

float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(87)), vdupq_n_f32(-87));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693359375f), n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.f / 720);
    for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

void scale_norm(Vec& x, int n, int d, float scale, float gain) {
    for (int r = 0; r < n; ++r) {
        float *a = &x[r * d], sum = 0;
        for (int i = 0; i < d; ++i) sum += a[i] * a[i];
        const float f = gain / std::max(std::sqrt(sum) * scale, 1e-5f);
        for (int i = 0; i < d; ++i) a[i] *= f;
    }
}
}  // namespace

struct FbtHead {
    int cells, nx, ny;
    float s1, g1, s2, g2;
    Matrix mlp, uv, o, cx, cy;
    Vec gamma, beta, res;

    // Weights as written by export_head.py: f32 in the order read here.
    bool load(const char* path, int cells_, int nx_, int ny_) {
        cells = cells_, nx = nx_, ny = ny_;
        std::ifstream f(path, std::ios::binary);
        auto read = [&](size_t n) {
            Vec v(n);
            f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
            return v;
        };
        s1 = read(1)[0], read(1), g1 = read(1)[0];
        mlp.set(read(cells * D), cells, D);
        s2 = read(1)[0], read(1), g2 = read(1)[0];
        uv.set(read(D * UV), D, UV);
        gamma = read(2 * S), beta = read(2 * S), read(1);
        o.set(read(E * D), E, D);
        res = read(D);
        cx.set(read(D * nx), D, nx), cy.set(read(D * ny), D, ny);
        // Neither too short nor meant for another input size.
        return f && f.peek() == std::ifstream::traits_type::eof();
    }

    // `in`: K channels, 16 of them interleaved per cell. `x`, `y`: OUT rows of nx and ny bins.
    void run(const Half* in, float* x, float* y) const {
        Vec f(K * cells), t(K * D), u(K * UV), q(K * S), a(K * K), z(OUT * E), out(OUT * D);
        std::vector<Half> keys(S * PANEL);
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < cells; ++i) f[k * cells + i] = in[(k / 16 * cells + i) * 16 + k % 16];
        scale_norm(f, K, cells, s1, g1);
        multiply(f.data(), K, cells, mlp.p.data(), D, t.data());
        Vec tn = t;
        scale_norm(tn, K, D, s2, g2);
        multiply(tn.data(), K, D, uv.p.data(), UV, u.data());
        static_assert(K * UV % 4 == 0, "whole vectors");
        for (size_t i = 0; i < u.size(); i += 4) {  // SiLU
            const float32x4_t v = vld1q_f32(&u[i]);
            vst1q_f32(&u[i], vdivq_f32(v, vaddq_f32(vdupq_n_f32(1), exp4(vnegq_f32(v)))));
        }
        for (int r = 0; r < K; ++r)
            for (int i = 0; i < S; ++i) {
                const float b = u[r * UV + 2 * E + i];
                q[r * S + i] = b * gamma[i] + beta[i];
                keys[i * PANEL + r] = b * gamma[S + i] + beta[S + i];
            }
        multiply(q.data(), K, S, keys.data(), K, a.data());
        for (float& v : a) {
            v = std::max(v / std::sqrt(static_cast<float>(S)), 0.f);
            v *= v;
        }
        for (int j = 0; j < OUT; ++j) {
            const int r = ORDER[j];
            float* s = &z[j * E];
            for (int c = 0; c < K; ++c) {
                const float w = a[r * K + c];
                const float* v = &u[c * UV + E];
                if (w > 0)
                    for (int i = 0; i < E; ++i) s[i] += w * v[i];
            }
            for (int i = 0; i < E; ++i) s[i] *= u[r * UV + i];
        }
        multiply(z.data(), OUT, E, o.p.data(), D, out.data());
        for (int j = 0; j < OUT; ++j)
            for (int i = 0; i < D; ++i) out[j * D + i] += t[ORDER[j] * D + i] * res[i];
        multiply(out.data(), OUT, D, cx.p.data(), nx, x);
        multiply(out.data(), OUT, D, cy.p.data(), ny, y);
    }
};

extern "C" {
// Null if the file does not fit.
FbtHead* fbt_head_load(const char* path, int cells, int nx, int ny) {
    auto* h = new (std::nothrow) FbtHead;
    if (h && !h->load(path, cells, nx, ny)) {
        delete h;
        return nullptr;
    }
    return h;
}
void fbt_head_free(FbtHead* h) { delete h; }
void fbt_head_run(const FbtHead* h, const uint16_t* in, float* x, float* y) {
    h->run(reinterpret_cast<const Half*>(in), x, y);
}
}
