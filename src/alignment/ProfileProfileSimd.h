#ifndef MMSEQS_PROFILE_PROFILE_SIMD_H
#define MMSEQS_PROFILE_PROFILE_SIMD_H

#include "ProfileProfile.h"

#include <array>
#include <cmath>
#include <cstdint>

#if defined(__AVX2__) && defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
#define MMSEQS_PROFILE_AVX2
#include <immintrin.h>

#ifdef MMSEQS_PROFILE_MVEC
extern "C" __m256 _ZGVdN8v_log2f(__m256);
#endif

namespace ProfileProfile {
namespace Simd {

constexpr size_t lanes = 4;
using Result = std::array<double, lanes>;

// Query features are position-major. Targets are feature-major, with the
// four targets interleaved at each position. One validity bit per channel.
struct Features {
    std::array<std::vector<float>, 2> channel;
    std::vector<int32_t> mask;

    void reset(size_t size, size_t dimensions, size_t channels) {
        mask.assign(size, 0);
        for (size_t k = 0; k < channels; ++k) channel[k].assign(dimensions * size, 0.f);
    }
};

struct Workspace {
    std::array<std::vector<float>, 2> products;
    Scratch dp;
};

// Reuse each pair of target vectors across a block of query positions.
// Padding is confined to the target and rounds its stride up to 16 floats.
template<size_t dimensions, size_t rows>
inline void multiply(const float *query, const float *target, float *out, size_t stride) {
    for (size_t j = 0; j < stride; j += 16) {
        __m256 lo[rows] = {}, hi[rows] = {};
        for (size_t a = 0; a < dimensions; ++a) {
            const __m256 x = _mm256_loadu_ps(target + a * stride + j);
            const __m256 y = _mm256_loadu_ps(target + a * stride + j + 8);
            for (size_t r = 0; r < rows; ++r) {
                const __m256 q = _mm256_set1_ps(query[r * dimensions + a]);
                lo[r] = _mm256_fmadd_ps(q, x, lo[r]);
                hi[r] = _mm256_fmadd_ps(q, y, hi[r]);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            _mm256_storeu_ps(out + r * stride + j, lo[r]);
            _mm256_storeu_ps(out + r * stride + j + 8, hi[r]);
        }
    }
}

inline void logarithms(float *values, size_t count, bool vectorLog) {
#ifdef MMSEQS_PROFILE_MVEC
    if (vectorLog) {
        for (size_t i = 0; i < count; i += 8) {
            // Zero features mark inactive columns. Feed one to log2 for a zero contribution.
            const __m256 x = _mm256_loadu_ps(values + i);
            const __m256 active = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
            _mm256_storeu_ps(values + i, _ZGVdN8v_log2f(_mm256_blendv_ps(_mm256_set1_ps(1), x, active)));
        }
        return;
    }
#else
    (void)vectorLog;
#endif
    for (size_t i = 0; i < count; ++i) {
        if (values[i] > 0.f) values[i] = std::log2(values[i]);
    }
}

// One independent local alignment per lane. The diagonal and horizontal
// states carry along a row. Both gaps open from H, including opposite gaps.
// A padded suffix scores zero and cannot increase the local maximum.
template<size_t dimensions, size_t channels>
Result align(const Features &query, const Features &target, const std::array<double, 2> &weights,
             double open, double extend, double offset, bool vectorLog, Workspace &w) {
    // Expected scores use 40 features, overlap uses 20. Fill each complete
    // tile with whole blocks so only the final tile needs a remainder loop.
    constexpr size_t block = dimensions == 40 ? 6 : 4;
    constexpr size_t tile = dimensions == 40 ? 30 : 64;
    const size_t stride = target.mask.size();
    const size_t length = query.mask.size();
    const double impossible = -std::numeric_limits<double>::infinity();
    w.dp.best.assign(stride, 0.);
    w.dp.vertical.assign(stride, impossible);
    for (size_t k = 0; k < channels; ++k) w.products[k].resize(std::min(length, tile) * stride);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d gapOpen = _mm256_set1_pd(open), gapExtend = _mm256_set1_pd(extend);
    __m256d maximum = zero;
    for (size_t start = 0; start < length; start += tile) {
        const size_t rows = std::min(tile, length - start);
        for (size_t k = 0; k < channels; ++k) {
            const float *q = query.channel[k].data() + start * dimensions;
            const float *t = target.channel[k].data();
            float *p = w.products[k].data();
            size_t i = 0;
            for (; i + block <= rows; i += block)
                multiply<dimensions, block>(q + i * dimensions, t, p + i * stride, stride);
            for (; i < rows; ++i) multiply<dimensions, 1>(q + i * dimensions, t, p + i * stride, stride);
            if (dimensions == 20) logarithms(p, rows * stride, vectorLog);
        }
        for (size_t i = 0; i < rows; ++i) {
            const __m128i mask = _mm_set1_epi32(query.mask[start + i]);
            __m256d diagonal = zero, left = zero, horizontal = _mm256_set1_pd(impossible);
            for (size_t j = 0; j < stride; j += lanes) {
                const __m128i valid = _mm_loadu_si128(reinterpret_cast<const __m128i *>(target.mask.data() + j));
                const __m128i active = _mm_cmpgt_epi32(_mm_and_si128(mask, valid), _mm_setzero_si128());
                __m256d match = zero;
                for (size_t k = 0; k < channels; ++k) {
                    const float *p = w.products[k].data() + i * stride + j;
                    __m256d term = _mm256_cvtps_pd(_mm_loadu_ps(p));
                    if (dimensions == 40) term = _mm256_mul_pd(term, _mm256_set1_pd(.5));
                    match = _mm256_add_pd(match, _mm256_mul_pd(term, _mm256_set1_pd(weights[k])));
                }
                match = _mm256_add_pd(match, _mm256_and_pd(_mm256_set1_pd(offset),
                                     _mm256_castsi256_pd(_mm256_cvtepi32_epi64(active))));
                const __m256d above = _mm256_loadu_pd(w.dp.best.data() + j);
                const __m256d vertical = _mm256_max_pd(_mm256_sub_pd(above, gapOpen),
                        _mm256_sub_pd(_mm256_loadu_pd(w.dp.vertical.data() + j), gapExtend));
                horizontal = _mm256_max_pd(_mm256_sub_pd(left, gapOpen), _mm256_sub_pd(horizontal, gapExtend));
                left = _mm256_max_pd(_mm256_max_pd(zero, _mm256_add_pd(diagonal, match)),
                                     _mm256_max_pd(vertical, horizontal));
                diagonal = above;
                _mm256_storeu_pd(w.dp.vertical.data() + j, vertical);
                _mm256_storeu_pd(w.dp.best.data() + j, left);
                maximum = _mm256_max_pd(maximum, left);
            }
        }
    }
    Result result;
    _mm256_storeu_pd(result.data(), maximum);
    return result;
}

} // namespace Simd
} // namespace ProfileProfile
#endif
#endif
