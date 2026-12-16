#include "attention.h"
#include <algorithm>
#include <c10/util/Half.h>
#include <cmath>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#include <sleef.h>
#endif

namespace {

// Clamp the window in the query's own dilation lattice. Suppress duplicate
// keys in the dilated window, just as the dense overlap mask does on CUDA.
inline int start(int p, int length, int size, int dilation) {
    const int phase = p % dilation;
    const int last = (length - 1 - phase) / dilation + 1 - size;
    return phase + dilation * std::clamp(p / dilation - size/2, 0, last);
}

void neighborhood(int* ids, int y, int x, const Attention& a) {
    const int top = start(y, a.height, a.local, 1), left = start(x, a.width, a.local, 1);
    for (int i = 0; i < a.local; ++i) {
        for (int j = 0; j < a.local; ++j) ids[j] = (top+i)*a.width + left+j;
        ids += a.local;
    }
    const int sy = start(y, a.height, a.sparse, a.dilation);
    const int sx = start(x, a.width, a.sparse, a.dilation);
    for (int i = 0; i < a.sparse; ++i) {
        const int yy = sy + i*a.dilation;
        const bool overlap = yy >= top && yy < top+a.local;
        #pragma omp simd
        for (int j = 0; j < a.sparse; ++j) {
            const int xx = sx + j*a.dilation;
            ids[j] = overlap && xx >= left && xx < left+a.local ? -1 : yy*a.width+xx;
        }
        ids += a.sparse;
    }
}

template<int D>
inline void dot_products(const float* q, const float* keys, const int* ids,
                         float* scores, int count, int n, int dim) {
    const int d = D ? D : dim;
    for (int j = 0; j < count; ++j) {
        if (unsigned(ids[j]) >= unsigned(n)) {
            scores[j] = -INFINITY;
            continue;
        }
        const float* k = keys + size_t(ids[j])*d;
        float s = 0;
        #pragma omp simd reduction(+:s)
        for (int c = 0; c < d; ++c) s += q[c] * k[c];
        scores[j] = s;
    }
}

// Only the cross-layer copy is compressed. A power-of-two scale preserves
// small probabilities when converting to binary16. AV still uses FP32.
inline void store_dense(unsigned short* dst, const float* src, int count) {
    int j = 0;
#if defined(__AVX512F__)
    for (; j <= count-16; j+=16) {
        auto v = _mm512_mul_ps(_mm512_loadu_ps(src+j), _mm512_set1_ps(32768.f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j), _mm512_cvtps_ph(v, 0));
    }
#endif
    for (; j < count; ++j) dst[j] = c10::Half(src[j]*32768.f).x;
}

inline void load_dense(float* dst, const unsigned short* src, int count) {
    int j = 0;
#if defined(__AVX512F__)
    for (; j <= count-16; j+=16) {
        auto v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j)));
        _mm512_storeu_ps(dst+j, _mm512_mul_ps(v, _mm512_set1_ps(1.f/32768.f)));
    }
#endif
    for (; j < count; ++j) dst[j] = float(c10::Half(src[j], c10::Half::from_bits())) / 32768.f;
}

inline void normalize(float* scores, const float* prev, int count, float eps) {
    float mx = -INFINITY;
    #pragma omp simd reduction(max:mx)
    for (int j = 0; j < count; ++j) mx = std::max(mx, scores[j]);
    int j = 0;
#if defined(__AVX512F__)
    for (; j <= count-16; j+=16) {
        auto t = _mm512_sub_ps(_mm512_loadu_ps(scores+j),_mm512_set1_ps(mx));
        _mm512_storeu_ps(scores+j, Sleef_expf16_u10(t));
    }
#elif defined(__AVX2__)
    for (; j <= count-8; j+=8) {
        auto t = _mm256_sub_ps(_mm256_loadu_ps(scores+j),_mm256_set1_ps(mx));
        _mm256_storeu_ps(scores+j, Sleef_expf8_u10(t));
    }
#endif
    for (; j < count; ++j) scores[j] = std::exp(scores[j]-mx);
    float sum = 0.f;
    #pragma omp simd reduction(+:sum)
    for (int i = 0; i < count; ++i) sum += scores[i];
    float inv = 1.f / sum;
    if (prev) {
        float den = 0.f;
        #pragma omp simd reduction(+:den)
        for (int i = 0; i < count; ++i) {
            scores[i] = (scores[i]*inv)*prev[i] + eps;
            den += scores[i];
        }
        inv = 1.f / (den+eps);
    }
    #pragma omp simd
    for (int i = 0; i < count; ++i) scores[i] *= inv;
}

template<int D>
inline void aggregate(const float* prob, const float* values, const int* ids,
                      float* out, int count, int n, int dim) {
    const int d = D ? D : dim;
    alignas(64) float acc[D ? D : 256] = {};
    for (int j = 0; j < count; ++j) {
        if (unsigned(ids[j]) >= unsigned(n)) continue;
        const float* v = values + size_t(ids[j])*d;
        const float weight = prob[j];
        #pragma omp simd
        for (int c = 0; c < d; ++c) acc[c] += weight * v[c];
    }
    std::copy_n(acc,d,out);
}

struct Candidate { float prob; int id; };
template<int D>
void evaluate(const Attention& a) {
    const int n = a.height*a.width, d = a.dim, local_count = a.local*a.local;
    const int radius = a.local/2;
    #pragma omp parallel num_threads(a.threads)
    {
        std::vector<int> local(a.indices ? 0 : a.count);
        std::vector<float> scores(a.count), history(a.previous_dense ? a.count : 0);
        std::vector<Candidate> selected(a.pruned ? a.count : 0);
        #pragma omp for schedule(static)
        for (int row = 0; row < a.groups*n; ++row) {
            const int group = row/n, token = row%n, head = group%a.heads;
            const size_t base = size_t(group)*n*d;
            const int y = token/a.width, x = token%a.width;
            if (!a.indices) neighborhood(local.data(), y, x, a);
            const int* ids = a.indices ? a.indices + size_t(row)*a.count : local.data();
            dot_products<D>(a.q + size_t(row)*d, a.k + base, ids, scores.data(), a.count,n,d);
            if (!a.indices && a.bias && y >= radius && y < a.height-radius &&
                x >= radius && x < a.width-radius) {
                for (int j = 0; j < local_count; ++j)
                    scores[j] += a.bias[head*local_count+j];
            }
            const float* prev = a.previous ? a.previous+size_t(row)*a.count : nullptr;
            if (a.previous_dense) {
                load_dense(history.data(), a.previous_dense + size_t(row)*a.count, a.count);
                prev = history.data();
            }
            normalize(scores.data(), prev, a.count, a.eps);
            float* prob = a.prob ? a.prob + size_t(row)*a.keep : scores.data();
            if (a.save_dense) {
                store_dense(a.save_dense + size_t(row)*a.keep, scores.data(), a.keep);
            } else if (a.pruned) {
                int* dst = a.pruned + size_t(row)*a.keep;
                for (int j = 0; j < a.count; ++j) selected[j] = {scores[j], ids[j]};
                // The following layers carry each probability together with its ID.
                // Only propagation needs ranked neighbors, and it ranks them afresh.
                std::nth_element(selected.begin(), selected.begin()+a.keep-1, selected.end(),
                                 [](Candidate l, Candidate r){return l.prob > r.prob;});
                for (int j = 0; j < a.keep; ++j) {
                    prob[j] = selected[j].prob;
                    dst[j] = selected[j].id;
                }
                ids = dst;
            } else {
                std::copy_n(scores.data(),a.keep,prob);
            }
            auto out = a.output + ((size_t(group/a.heads)*n+token)*a.heads+head)*d;
            aggregate<D>(prob,a.v+base,ids,out,a.keep,n,d);
        }
    }
}

} // namespace

void run_attention(const Attention& a) {
    switch(a.dim) {
        case 40: evaluate<40>(a); break;
        case 20: evaluate<20>(a); break;
        case 18: evaluate<18>(a); break;
        default: evaluate<0>(a);
    }
}
