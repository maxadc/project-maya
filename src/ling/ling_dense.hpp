// src/ling/ling_dense.hpp - full-precision dense matrices (F32, F16, BF16) for maya-ling's loader.
//
// maya-ling's matrix-vector kernels read ggml's block types (Q8_0, Q6_K, the i-quants).  A GGUF that keeps the output
// head, ssm_beta, attn_gate, eh_proj (or any dense matrix) in F32 / F16 / BF16 is turned into Q8_0 rows while it is
// loaded - ggml's own quantize_row_q8_0_ref (a 32-value block: d = max|x| / 127 kept as F16, each value
// round(x / d) as int8), the format the kernels already read for a Q8_0 file.  The result is the Q8_0 the same
// weights give in llama.cpp; matrices a file already holds in a K-quant or an i-quant are not touched by any of this.
// F16 -> F32 is exact and is used for the router (which the kernels read in F32 or BF16).
//
// The 32-value legacy block types (Q4_0, Q4_1, Q5_0, Q5_1) are the exception: llama.cpp leaves the small MLA matrices
// attn_k_b / attn_v_b in one of them (Ling-3.2-air's Q4_K_M keeps every attn_k_b in Q5_0), and the kernels read none of
// them.  legacy_to_q8_0() decodes such a matrix with ggml's own dequantizer and quantises the values to Q8_0 - one
// Q8_0 step of error over a value the file held in 4 or 5 bits, the same step an F16 matrix takes.
//
// Host code only, no CUDA: tests/ling_unit_test.cpp runs it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ling::dense {

constexpr int kF32 = 0, kF16 = 1, kQ4_0 = 2, kQ4_1 = 3, kQ5_0 = 6, kQ5_1 = 7, kQ8_0 = 8, kBF16 = 30;
constexpr size_t kQ8Block = 32, kQ8Bytes = 34;

inline bool is_float_type(int t) { return t == kF32 || t == kF16 || t == kBF16; }
/// The 32-value block types a GGUF may hold a matrix in that the kernels do not read (legacy_to_q8_0 turns them into
/// Q8_0 rows as the model loads).
inline bool is_legacy_type(int t) { return t == kQ4_0 || t == kQ4_1 || t == kQ5_0 || t == kQ5_1; }
/// Bytes of one 32-value block of a legacy type (ggml's block_q4_0 / block_q4_1 / block_q5_0 / block_q5_1).
inline size_t legacy_block_bytes(int t) {
    switch (t) {
        case kQ4_0: return 18;
        case kQ4_1: return 20;
        case kQ5_0: return 22;
        case kQ5_1: return 24;
        default: return 0;
    }
}
inline size_t element_bytes(int t) { return t == kF32 ? 4 : 2; }

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {                       // subnormal: normalise
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) {   // round to nearest even, as ggml's GGML_FP32_TO_FP16
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t a = x & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));   // inf / nan
    if (a >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);                                     // rounds past 65504
    if (a < 0x38800000u) {                                                                         // subnormal or zero
        if (a < 0x33000000u) return (uint16_t) sign;
        const uint32_t m = (a & 0x7fffffu) | 0x800000u;
        const int sh = 126 - (int) (a >> 23);                                                      // 14 .. 24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((a >> 13) - (112u << 10));                  // exponent rebias, 10 mantissa bits
    const uint32_t rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// One value of a float-typed row.
inline float load_value(int type, const uint8_t* p, size_t i) {
    if (type == kF32) {
        float f;
        std::memcpy(&f, p + i * 4, 4);
        return f;
    }
    uint16_t h;
    std::memcpy(&h, p + i * 2, 2);
    return type == kF16 ? f16_to_f32(h) : bf16_to_f32(h);
}

/// One 32-value block of a legacy type as floats - ggml's dequantize_row_q4_0 / _q4_1 / _q5_0 / _q5_1:
///   Q4_0  { d,          qs[16] }               v = d (q - 8)
///   Q4_1  { d, m,       qs[16] }               v = d q + m
///   Q5_0  { d, qh[4],   qs[16] }               v = d (q - 16)
///   Q5_1  { d, m, qh[4], qs[16] }              v = d q + m
/// q is 4 bits, or 5 with the 5th bit from qh: value j is bit j of its little-endian 32-bit word (values 16..31:
/// bits 16..31).  The low nibbles of qs are values 0..15 and the high nibbles 16..31.
inline void legacy_block_to_f32(int type, const uint8_t* block, float* out) {
    uint16_t h;
    std::memcpy(&h, block, 2);
    const float d = f16_to_f32(h);
    float m = 0.0f;
    const uint8_t *qh = nullptr, *qs = nullptr;
    switch (type) {
        case kQ4_0: qs = block + 2; break;
        case kQ4_1: std::memcpy(&h, block + 2, 2); m = f16_to_f32(h); qs = block + 4; break;
        case kQ5_0: qh = block + 2; qs = block + 6; break;
        case kQ5_1: std::memcpy(&h, block + 2, 2); m = f16_to_f32(h); qh = block + 4; qs = block + 8; break;
        default: throw std::runtime_error("GGUF: " + std::to_string(type) + ": not a 32-value block type");
    }
    uint32_t hb = 0;
    if (qh) hb = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) | ((uint32_t) qh[3] << 24);
    const bool five = type == kQ5_0 || type == kQ5_1, minus = type == kQ5_0 || type == kQ4_0;
    for (int j = 0; j < 16; ++j) {
        int q0 = qs[j] & 0x0f, q1 = qs[j] >> 4;
        if (five) {
            q0 |= (int) ((hb >> j) & 1u) << 4;
            q1 |= (int) ((hb >> (j + 16)) & 1u) << 4;
        }
        out[j] = minus ? d * (float) (q0 - (five ? 16 : 8)) : d * (float) q0 + m;
        out[j + 16] = minus ? d * (float) (q1 - (five ? 16 : 8)) : d * (float) q1 + m;
    }
}

/// One block of 32 floats as Q8_0 (ggml's quantize_row_q8_0_ref): d = max|x| / 127 kept as F16, each value
/// round(x / d) as int8.
inline void quantize_block_q8_0(const float* v, uint8_t* out) {
    float amax = 0.0f;
    for (size_t j = 0; j < kQ8Block; ++j) amax = std::fmax(amax, std::fabs(v[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t dh = f32_to_f16(d);
    std::memcpy(out, &dh, 2);
    for (size_t j = 0; j < kQ8Block; ++j) out[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
}

/// Bytes of `rows` rows of k values as Q8_0 (k a multiple of 32).
inline size_t q8_0_bytes(uint64_t rows, uint64_t k) { return (size_t) (rows * (k / kQ8Block) * kQ8Bytes); }

/// ggml's quantize_row_q8_0_ref over rows * k values of a float-typed tensor (F32, F16 or BF16, rows k apart) into
/// dst (q8_0_bytes(rows, k) bytes).  Throws when the type is not a float one, k is not a multiple of 32, or a value is
/// not finite (a block scale of inf / nan would be silent garbage).
inline void to_q8_0(int type, const uint8_t* src, uint64_t rows, uint64_t k, uint8_t* dst, const std::string& what = "") {
    if (!is_float_type(type)) throw std::runtime_error("GGUF: " + what + ": not a full-precision type");
    if (k == 0 || k % kQ8Block != 0)
        throw std::runtime_error("GGUF: " + what + ": a full-precision matrix needs rows of a multiple of 32 values");
    for (uint64_t r = 0; r < rows; ++r) {
        const uint8_t* row = src + (size_t) (r * k) * element_bytes(type);
        uint8_t* out = dst + (size_t) (r * (k / kQ8Block)) * kQ8Bytes;
        for (uint64_t b = 0; b < k / kQ8Block; ++b, out += kQ8Bytes) {
            float v[kQ8Block];
            for (size_t j = 0; j < kQ8Block; ++j) {
                v[j] = load_value(type, row, (size_t) (b * kQ8Block + j));
                if (!std::isfinite(v[j])) throw std::runtime_error("GGUF: " + what + ": a value is not finite");
            }
            quantize_block_q8_0(v, out);
        }
    }
}

/// The same as a vector (all of `elements` values, rows of k).
inline std::vector<uint8_t> to_q8_0(int type, const uint8_t* src, uint64_t elements, uint64_t k, const std::string& what) {
    if (k == 0 || elements % k != 0) throw std::runtime_error("GGUF: " + what + ": ragged rows");
    std::vector<uint8_t> out(q8_0_bytes(elements / k, k));
    to_q8_0(type, src, elements / k, k, out.data(), what);
    return out;
}

/// A tensor of a legacy 32-value block type (Q4_0, Q4_1, Q5_0, Q5_1 - is_legacy_type) as Q8_0 rows of k values: the
/// values ggml's dequantizer gives, then ggml's quantize_row_q8_0_ref over them.  Throws when the type is not a legacy
/// one, k is not a multiple of 32, the values are not rows of k, or a value is not finite.
inline std::vector<uint8_t> legacy_to_q8_0(int type, const uint8_t* src, uint64_t elements, uint64_t k,
                                           const std::string& what = "") {
    const size_t bb = legacy_block_bytes(type);
    if (bb == 0) throw std::runtime_error("GGUF: " + what + ": not a 32-value block type");
    if (k == 0 || k % kQ8Block != 0)
        throw std::runtime_error("GGUF: " + what + ": a matrix of 32-value blocks needs rows of a multiple of 32 values");
    if (elements % k != 0) throw std::runtime_error("GGUF: " + what + ": ragged rows");
    const uint64_t rows = elements / k;
    std::vector<uint8_t> out(q8_0_bytes(rows, k));
    for (uint64_t r = 0; r < rows; ++r) {
        const uint8_t* row = src + (size_t) (r * (k / kQ8Block)) * bb;
        uint8_t* dst = out.data() + (size_t) (r * (k / kQ8Block)) * kQ8Bytes;
        for (uint64_t b = 0; b < k / kQ8Block; ++b, row += bb, dst += kQ8Bytes) {
            float v[kQ8Block];
            legacy_block_to_f32(type, row, v);
            for (size_t j = 0; j < kQ8Block; ++j)
                if (!std::isfinite(v[j])) throw std::runtime_error("GGUF: " + what + ": a value is not finite");
            quantize_block_q8_0(v, dst);
        }
    }
    return out;
}

/// F16 (or F32, BF16) values as F32, exactly.
inline std::vector<float> to_f32(int type, const uint8_t* src, uint64_t elements) {
    std::vector<float> out((size_t) elements);
    for (uint64_t i = 0; i < elements; ++i) out[(size_t) i] = load_value(type, src, (size_t) i);
    return out;
}

}  // namespace ling::dense
