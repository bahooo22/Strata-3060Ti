// q36_fdec_decode.cuh - the code unpackers the FDEC decode kernel shares (q36_engine.cu) and the golden test
// (tests/cuda/fdec_decode_golden.cu) checks: a KV code word becomes half2 pairs for mma.m16n8k16.
//
// KV_Q8: one byte per key, signed (the caller removes the 0x80 bias before calling).  KV_Q4: one nibble per key,
// value n - 8.  Both use the mantissa trick: a half 0x6400|n reads as 1024 + n (representable exactly up to 2048),
// so HSUB2 by 1032 gives n - 8 and by 1152 gives (byte - 128) for the biased q8 codes.
// KV_FP8: one E4M3 byte per key (the q36 FP8 pools, kv_fp8.hpp).  No bias and no mantissa trick: the code IS the
// float, so the unpacker converts the exponent/mantissa fields.  Ada (sm_890) has a hardware cvt; on sm_86 and
// earlier the fields are shifted by hand, which is the same arithmetic kv_fp8_to_f32 does.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

// the q4_0 / fp8 KV type values (engine's KvType enum: KV_Q4 = 4, KV_FP8 = 58); the header stays free of the enum
constexpr int kFdecQ4Type = 4;
constexpr int kFdecFp8Type = 58;

// q8: four biased bytes -> half2 (b0 - 128, b1 - 128) for the byte pair the selector names (0x4140: bytes 0,1)
__device__ __forceinline__ uint32_t fdec_i8pair(uint32_t w, uint32_t sel) {
    uint32_t x = __byte_perm(w, 0x64646464u, sel);
    half2 h = __hsub2(*reinterpret_cast<half2*>(&x), __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t*>(&h);
}

// q4: four nibble codes one per byte -> half2 (n0 - 8, n1 - 8) for the byte pair the selector names
__device__ __forceinline__ uint32_t fdec_nib_pair(uint32_t x, uint32_t sel) {
    uint32_t h = __byte_perm(x, 0x64646464u, sel);
    half2 v = __hsub2(*reinterpret_cast<half2*>(&h), __float2half2_rn(1032.0f));
    return *reinterpret_cast<uint32_t*>(&v);
}

// one E4M3 byte -> the half BIT PATTERN of its value (FP16 holds every E4M3 number exactly, so no rounding and no
// dependence on the sm_890 hardware cvt: this is the field arithmetic of kv_fp8_to_f32 in kv_fp8.hpp)
__device__ __forceinline__ uint32_t fdec_e4m3_half(uint32_t b) {
    const uint32_t mag = b & 0x7Fu, sgn = (b & 0x80u) << 8;
    if (mag >= 8u) return sgn | ((mag << 7) + 0x2000u);   // normal: exponent (mag>>3) + 8, mantissa (mag&7) << 7
    const half h = __float2half_rn((float) mag * (1.0f / 512.0f));   // subnormal: mag * 2^-9, 0 <= mag < 8
    return sgn | (uint32_t) __half_as_ushort(h);
}

// fp8: four E4M3 bytes -> half2 (v(b_i), v(b_j)) for the same byte pairs the q8/q4 selectors name
__device__ __forceinline__ uint32_t fdec_fp8_pair(uint32_t x, uint32_t sel) {
    const uint32_t p = __byte_perm(x, 0u, sel);   // byte i lands in bits 0..7, byte j in bits 16..23
    return fdec_e4m3_half(p & 0xFFu) | (fdec_e4m3_half((p >> 16) & 0xFFu) << 16);
}

__device__ __forceinline__ uint32_t fdec_mul2(uint32_t x, half2 s) {
    half2 h = __hmul2(*reinterpret_cast<half2*>(&x), s);
    return *reinterpret_cast<uint32_t*>(&h);
}

// one 4-code unit -> a half2 code pair: q8 codes are bytes (the 0x80 bias removed by the caller), q4 codes are
// nibbles widened to bytes by the caller (__byte_perm with 0x5140), fp8 codes are E4M3 bytes taken as they are
__device__ __forceinline__ uint32_t fdec_code_pair(uint32_t x, int td, uint32_t sel) {
    if (td == kFdecQ4Type) return fdec_nib_pair(x, sel);
    return td == kFdecFp8Type ? fdec_fp8_pair(x, sel) : fdec_i8pair(x, sel);
}
