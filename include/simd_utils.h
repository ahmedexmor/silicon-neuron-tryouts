#ifndef SIMD_UTILS_H
#define SIMD_UTILS_H

#include <algorithm>
#include <stdint.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define ARCH_ARM_NEON
#elif defined(__AVX2__)
#include <immintrin.h>
#define ARCH_X86_AVX2
#else
#define ARCH_GENERIC
#endif

inline int16_t saturating_add_i16(int16_t a, int16_t b) {
    int32_t sum = static_cast<int32_t>(a) + static_cast<int32_t>(b);
    if (sum > 32767) return 32767;
    if (sum < -32768) return -32768;
    return static_cast<int16_t>(sum);
}

// -----------------------------------------------------------------------------
// 1. Sparse Accumulation: Saturating add of int8_t weights to int16_t potentials
// -----------------------------------------------------------------------------
inline void simd_add_row_int8_to_int16(int16_t* accumulator, const int8_t* row, int size) {
#if defined(ARCH_ARM_NEON)
    int i = 0;
    if (size % 16 == 0) {
        for (; i < size; i += 16) {
            int8x16_t w = vld1q_s8(row + i);
            int16x8_t acc_low = vld1q_s16(accumulator + i);
            int16x8_t acc_high = vld1q_s16(accumulator + i + 8);
            vst1q_s16(accumulator + i, vqaddq_s16(acc_low, vmovl_s8(vget_low_s8(w))));
            vst1q_s16(accumulator + i + 8, vqaddq_s16(acc_high, vmovl_s8(vget_high_s8(w))));
        }
    } else if (size % 8 == 0) {
        for (; i < size; i += 8) {
            int8x8_t w = vld1_s8(row + i);
            int16x8_t acc = vld1q_s16(accumulator + i);
            vst1q_s16(accumulator + i, vqaddq_s16(acc, vmovl_s8(w)));
        }
    } else if (size == 100) {
        // Specialization for output size 100 (12 * 8 + 4)
        for (; i < 96; i += 8) {
            int8x8_t w = vld1_s8(row + i);
            int16x8_t acc = vld1q_s16(accumulator + i);
            vst1q_s16(accumulator + i, vqaddq_s16(acc, vmovl_s8(w)));
        }
        int8x8_t w = vld1_s8(row + 96);
        int16x8_t w_wide = vmovl_s8(w);
        int16x4_t w_last = vget_low_s16(w_wide);
        int16x4_t acc_last = vld1_s16(accumulator + 96);
        vst1_s16(accumulator + 96, vqadd_s16(acc_last, w_last));
        i = 100;
    } else {
        for (; i <= size - 8; i += 8) {
            int8x8_t w = vld1_s8(row + i);
            int16x8_t acc = vld1q_s16(accumulator + i);
            vst1q_s16(accumulator + i, vqaddq_s16(acc, vmovl_s8(w)));
        }
    }
    for (; i < size; ++i) {
        accumulator[i] = saturating_add_i16(accumulator[i], row[i]);
    }
#elif defined(ARCH_X86_AVX2)
    int i = 0;
    for (; i <= size - 16; i += 16) {
        __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i));
        __m256i w16 = _mm256_cvtepi8_epi16(w8);
        __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(accumulator + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(accumulator + i), _mm256_adds_epi16(acc, w16));
    }
    for (; i < size; ++i) {
        accumulator[i] = saturating_add_i16(accumulator[i], row[i]);
    }
#else
    for (int i = 0; i < size; ++i) {
        accumulator[i] = saturating_add_i16(accumulator[i], row[i]);
    }
#endif
}

// -----------------------------------------------------------------------------
// 2. Integer Dot Product: Computes sum(a[i] * b[i]) in 32-bit integer registers
// -----------------------------------------------------------------------------
inline int32_t simd_dot_product_int8(const int8_t* a, const int8_t* b, int size) {
#if defined(ARCH_ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t sum_vec = vdupq_n_s32(0);
    int i = 0;
    for (; i <= size - 16; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        sum_vec = vdotq_s32(sum_vec, va, vb);
    }
    int32_t sum = vgetq_lane_s32(sum_vec, 0) + vgetq_lane_s32(sum_vec, 1) +
                  vgetq_lane_s32(sum_vec, 2) + vgetq_lane_s32(sum_vec, 3);
    for (; i < size; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#elif defined(ARCH_ARM_NEON)
    int32x4_t sum_vec = vdupq_n_s32(0);
    int i = 0;
    for (; i <= size - 16; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t prod_low = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t prod_high = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        sum_vec = vpadalq_s16(sum_vec, prod_low);
        sum_vec = vpadalq_s16(sum_vec, prod_high);
    }
    int32_t sum = vgetq_lane_s32(sum_vec, 0) + vgetq_lane_s32(sum_vec, 1) +
                  vgetq_lane_s32(sum_vec, 2) + vgetq_lane_s32(sum_vec, 3);
    for (; i < size; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#elif defined(ARCH_X86_AVX2)
    __m256i sum_vec = _mm256_setzero_si256();
    int i = 0;
    for (; i <= size - 32; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));

        __m256i va16_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va));
        __m256i va16_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1));

        __m256i vb16_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb));
        __m256i vb16_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1));

        __m256i prod_low = _mm256_madd_epi16(va16_low, vb16_low);
        __m256i prod_high = _mm256_madd_epi16(va16_high, vb16_high);

        sum_vec = _mm256_add_epi32(sum_vec, _mm256_add_epi32(prod_low, prod_high));
    }
    alignas(32) int32_t temp[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(temp), sum_vec);
    int32_t sum = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];
    for (; i < size; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < size; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#endif
}

// -----------------------------------------------------------------------------
// 3. LIF Leak Decay: V = V - (V >> leak_shift)
// -----------------------------------------------------------------------------
inline void simd_apply_leak_int16(int16_t* accumulator, int size, int leak_shift) {
    if (leak_shift <= 0) return;
#if defined(ARCH_ARM_NEON)
    int i = 0;
    int16x8_t shift_vec = vdupq_n_s16(-leak_shift);
    for (; i <= size - 8; i += 8) {
        int16x8_t v = vld1q_s16(accumulator + i);
        int16x8_t v_shifted = vshlq_s16(v, shift_vec);
        vst1q_s16(accumulator + i, vsubq_s16(v, v_shifted));
    }
    for (; i < size; ++i) {
        accumulator[i] -= (accumulator[i] >> leak_shift);
    }
#elif defined(ARCH_X86_AVX2)
    int i = 0;
    __m128i shift_count = _mm_cvtsi32_si128(leak_shift);
    for (; i <= size - 16; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(accumulator + i));
        __m256i v_shifted = _mm256_sra_epi16(v, shift_count);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(accumulator + i), _mm256_sub_epi16(v, v_shifted));
    }
    for (; i < size; ++i) {
        accumulator[i] -= (accumulator[i] >> leak_shift);
    }
#else
    for (int i = 0; i < size; ++i) {
        accumulator[i] -= (accumulator[i] >> leak_shift);
    }
#endif
}

#endif // SIMD_UTILS_H
