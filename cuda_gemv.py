"""Optional NVRTC-compiled CUDA C++ __dp4a fused GEMV kernels for GGUF M=1 decode.

Uses PyTorch's bundled NVRTC shared library and the system CUDA driver (nvcuda.dll /
libcuda.so.1) directly via ctypes — zero nvcc, zero MSVC/gcc, zero extra dependencies.
Compiles native CUBIN for the active GPU in ~100 ms on first use and launches onto
torch.cuda.current_stream() (100% compatible with torch.cuda.CUDAGraph).
"""

import ctypes
import glob
import logging
import os
import sys
import gguf
import torch

_CUDA_GEMV_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

__constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int ret;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(ret) : "r"(a), "r"(b), "r"(c));
    return ret;
}

// 2-byte aligned 32-bit load (safe for Q6_K stride=210 and Q8_0 stride=34)
__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

__device__ __forceinline__ float load_scalar(const void* ptr, int idx, int dtype_id) {
    if (dtype_id == 0) return ((const float*)ptr)[idx];
    if (dtype_id == 1) return fp16_to_f32(((const uint16_t*)ptr)[idx]);
    return bf16_to_f32(((const uint16_t*)ptr)[idx]);
}

__device__ __forceinline__ void store_scalar(void* ptr, int idx, float val, int dtype_id) {
    if (dtype_id == 0) {
        ((float*)ptr)[idx] = val;
    } else if (dtype_id == 1) {
        ((uint16_t*)ptr)[idx] = f32_to_fp16(val);
    } else {
        ((uint16_t*)ptr)[idx] = f32_to_bf16(val);
    }
}

// 40-byte Q8_1 block: 32 int8 values + float d + float s (= d * sum(qs))
struct block_q8_1 {
    float d;
    float s;
    int32_t qs[8];
};

// Quantize input matrix x[M, K] (dtype_id: 0=f32, 1=f16, 2=bf16) -> block_q8_1[M, K/32]
extern "C" __global__ void quantize_q8_1(
    const void* __restrict__ x,
    block_q8_1* __restrict__ y,
    int K,
    int dtype_id
) {
    int blk = blockIdx.x;
    int m_idx = blockIdx.y;
    int tid = threadIdx.x; // 0..31
    int idx = blk * 32 + tid;
    int y_blk = m_idx * gridDim.x + blk;
    float v = (idx < K) ? load_scalar(x, m_idx * K + idx, dtype_id) : 0.0f;

    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int sum_q = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, offset);
    }

    int lane4 = tid & 3;
    int base = tid & ~3;
    int b0 = __shfl_sync(0xffffffff, q & 0xFF, base + 0);
    int b1 = __shfl_sync(0xffffffff, q & 0xFF, base + 1);
    int b2 = __shfl_sync(0xffffffff, q & 0xFF, base + 2);
    int b3 = __shfl_sync(0xffffffff, q & 0xFF, base + 3);
    if (lane4 == 0) {
        y[y_blk].qs[tid >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (tid == 0) {
        y[y_blk].d = d;
        y[y_blk].s = d * (float)sum_q;
    }
}

// Q4_K GEMV (144 bytes / 256 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_q4_k(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int sub = tid >> 2;          // 0..7
    int lane = tid & 3;          // 0..3
    int qs_group = sub >> 1;     // 0..3
    int shift = (sub & 1) << 2;  // 0 or 4
    int qs_off = 16 + qs_group * 32 + lane * 8;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 144;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks_per_row; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * 144;
        float d = fp16_to_f32(*(const uint16_t*)(bp));
        float dmin = fp16_to_f32(*(const uint16_t*)(bp + 2));

        const uint8_t* sc_ptr = bp + 4;
        uint8_t sc, m;
        if (sub < 4) {
            sc = sc_ptr[sub] & 63;
            m  = sc_ptr[sub + 4] & 63;
        } else {
            sc = (sc_ptr[sub + 4] & 0x0F) | ((sc_ptr[sub - 4] >> 6) << 4);
            m  = (sc_ptr[sub + 4] >> 4)   | ((sc_ptr[sub]     >> 6) << 4);
        }

        uint32_t q0 = *(const uint32_t*)(bp + qs_off);
        uint32_t q1 = *(const uint32_t*)(bp + qs_off + 4);
        int w0 = (int)((q0 >> shift) & 0x0F0F0F0Fu);
        int w1 = (int)((q1 >> shift) & 0x0F0F0F0Fu);

        const block_q8_1* xb = X + b * 8 + sub;
        int dot = dp4a(w0, xb->qs[lane * 2], 0);
        dot = dp4a(w1, xb->qs[lane * 2 + 1], dot);

        acc += d * (float)sc * xb->d * (float)dot;
        if (lane == 0) {
            acc -= dmin * (float)m * xb->s;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (tid == 0) {
        if (bias != nullptr) acc += load_scalar(bias, row, dtype_id);
        store_scalar(Y, row, acc, dtype_id);
    }
}

// Q5_K GEMV (176 bytes / 256 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_q5_k(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int sub = tid >> 2;          // 0..7
    int lane = tid & 3;          // 0..3
    int qs_group = sub >> 1;     // 0..3
    int shift = (sub & 1) << 2;  // 0 or 4
    int qh_off = 16 + lane * 8;
    int qs_off = 48 + qs_group * 32 + lane * 8;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 176;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks_per_row; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * 176;
        float d = fp16_to_f32(*(const uint16_t*)(bp));
        float dmin = fp16_to_f32(*(const uint16_t*)(bp + 2));

        const uint8_t* sc_ptr = bp + 4;
        uint8_t sc, m;
        if (sub < 4) {
            sc = sc_ptr[sub] & 63;
            m  = sc_ptr[sub + 4] & 63;
        } else {
            sc = (sc_ptr[sub + 4] & 0x0F) | ((sc_ptr[sub - 4] >> 6) << 4);
            m  = (sc_ptr[sub + 4] >> 4)   | ((sc_ptr[sub]     >> 6) << 4);
        }

        uint32_t q0 = *(const uint32_t*)(bp + qs_off);
        uint32_t q1 = *(const uint32_t*)(bp + qs_off + 4);
        uint32_t h0 = *(const uint32_t*)(bp + qh_off);
        uint32_t h1 = *(const uint32_t*)(bp + qh_off + 4);
        int w0 = (int)(((q0 >> shift) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4));
        int w1 = (int)(((q1 >> shift) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4));

        const block_q8_1* xb = X + b * 8 + sub;
        int dot = dp4a(w0, xb->qs[lane * 2], 0);
        dot = dp4a(w1, xb->qs[lane * 2 + 1], dot);

        acc += d * (float)sc * xb->d * (float)dot;
        if (lane == 0) {
            acc -= dmin * (float)m * xb->s;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (tid == 0) {
        if (bias != nullptr) acc += load_scalar(bias, row, dtype_id);
        store_scalar(Y, row, acc, dtype_id);
    }
}

// Q6_K GEMV (210 bytes / 256 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_q6_k(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int sub = tid >> 2;          // 0..7 (32-element group)
    int lane = tid & 3;          // 0..3 (8 elements within group)
    int half_idx = sub >> 2;     // 0 or 1
    int grp = sub & 3;           // 0..3
    int ql_off = half_idx * 64 + (grp & 1) * 32 + lane * 8;
    int ql_shift = (grp >> 1) << 2;
    int qh_off = 128 + half_idx * 32 + lane * 8;
    int qh_shift = grp * 2;
    int sc_off = 192 + sub * 2 + (lane >> 1);

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 210;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks_per_row; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * 210;
        float d = fp16_to_f32(*(const uint16_t*)(bp + 208));
        int8_t sc = (int8_t)bp[sc_off];

        uint32_t ql0 = load_u32_align2(bp + ql_off);
        uint32_t ql1 = load_u32_align2(bp + ql_off + 4);
        uint32_t qh0 = load_u32_align2(bp + qh_off);
        uint32_t qh1 = load_u32_align2(bp + qh_off + 4);

        int w0 = (int)(((ql0 >> ql_shift) & 0x0F0F0F0Fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4));
        int w1 = (int)(((ql1 >> ql_shift) & 0x0F0F0F0Fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4));

        const block_q8_1* xb = X + b * 8 + sub;
        int x0 = xb->qs[lane * 2];
        int x1 = xb->qs[lane * 2 + 1];

        int dot = dp4a(w0, x0, 0);
        dot = dp4a(w1, x1, dot);
        int sum_x = dp4a(0x01010101, x0, 0);
        sum_x = dp4a(0x01010101, x1, sum_x);

        acc += d * (float)sc * xb->d * (float)(dot - 32 * sum_x);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (tid == 0) {
        if (bias != nullptr) acc += load_scalar(bias, row, dtype_id);
        store_scalar(Y, row, acc, dtype_id);
    }
}

// Q8_0 single-pass batched GEMV for M=1..8 (34 bytes / 32 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_q8_0_m8(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id,
    int M
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int blk_lane = tid >> 2;     // 0..7
    int lane = tid & 3;          // 0..3
    int qs_off = 2 + lane * 8;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 34;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = blk_lane; b < n_blocks_per_row; b += 8) {
        const uint8_t* bp = row_ptr + (size_t)b * 34;
        float d = fp16_to_f32(*(const uint16_t*)(bp));

        int w0 = (int)load_u32_align2(bp + qs_off);
        int w1 = (int)load_u32_align2(bp + qs_off + 4);

        const block_q8_1* xb = X + b;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const block_q8_1* xbm = xb + m * n_blocks_per_row;
                acc[m] += d * xbm->d * (float)dp4a(w1, xbm->qs[lane * 2 + 1], dp4a(w0, xbm->qs[lane * 2], 0));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[m] += __shfl_down_sync(0xffffffff, acc[m], offset);
            }
        }
    }

    if (tid == 0) {
        float bval = (bias != nullptr) ? load_scalar(bias, row, dtype_id) : 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) store_scalar(Y, m * N + row, acc[m] + bval, dtype_id);
        }
    }
}

// Q8_0 GEMV (34 bytes / 32 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_q8_0(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int blk_lane = tid >> 2;     // 0..7 (8 blocks processed in parallel per warp)
    int lane = tid & 3;          // 0..3 (8 elements per thread)
    int qs_off = 2 + lane * 8;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 34;
    float acc = 0.0f;

    for (int b = blk_lane; b < n_blocks_per_row; b += 8) {
        const uint8_t* bp = row_ptr + (size_t)b * 34;
        float d = fp16_to_f32(*(const uint16_t*)(bp));

        int w0 = (int)load_u32_align2(bp + qs_off);
        int w1 = (int)load_u32_align2(bp + qs_off + 4);

        const block_q8_1* xb = X + b;
        int dot = dp4a(w0, xb->qs[lane * 2], 0);
        dot = dp4a(w1, xb->qs[lane * 2 + 1], dot);

        acc += d * xb->d * (float)dot;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (tid == 0) {
        if (bias != nullptr) acc += load_scalar(bias, row, dtype_id);
        store_scalar(Y, row, acc, dtype_id);
    }
}

// IQ4_XS GEMV (136 bytes / 256 elems), 1 warp per row, 4 rows per CTA
extern "C" __global__ void gemv_iq4_xs(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    void* __restrict__ Y,
    const void* __restrict__ bias,
    int N,
    int n_blocks_per_row,
    int dtype_id
) {
    __shared__ uint8_t s_lut[16];
    if (threadIdx.y == 0 && threadIdx.x < 16) {
        s_lut[threadIdx.x] = (uint8_t)KVALUES_IQ4NL[threadIdx.x];
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;

    int tid = threadIdx.x;
    int sub = tid >> 2;          // 0..7
    int lane = tid & 3;          // 0..3 (0,1 = low nibbles; 2,3 = high nibbles)
    int shift = (lane >> 1) << 2;
    int qs_off = 8 + sub * 16 + (lane & 1) * 8;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)n_blocks_per_row * 136;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks_per_row; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * 136;
        float d = fp16_to_f32(*(const uint16_t*)(bp));
        uint16_t scales_h = *(const uint16_t*)(bp + 2);
        uint8_t sc_l = (bp[4 + (sub >> 1)] >> ((sub & 1) << 2)) & 0x0F;
        uint8_t sc_h = (scales_h >> (2 * sub)) & 0x03;
        int sc = (int)(sc_l | (sc_h << 4)) - 32;

        uint32_t q0 = (*(const uint32_t*)(bp + qs_off)) >> shift;
        uint32_t q1 = (*(const uint32_t*)(bp + qs_off + 4)) >> shift;

        uint32_t w0 = ((uint32_t)s_lut[q0 & 0x0F])
                    | ((uint32_t)s_lut[(q0 >> 8) & 0x0F] << 8)
                    | ((uint32_t)s_lut[(q0 >> 16) & 0x0F] << 16)
                    | ((uint32_t)s_lut[(q0 >> 24) & 0x0F] << 24);
        uint32_t w1 = ((uint32_t)s_lut[q1 & 0x0F])
                    | ((uint32_t)s_lut[(q1 >> 8) & 0x0F] << 8)
                    | ((uint32_t)s_lut[(q1 >> 16) & 0x0F] << 16)
                    | ((uint32_t)s_lut[(q1 >> 24) & 0x0F] << 24);

        const block_q8_1* xb = X + b * 8 + sub;
        int dot = dp4a((int)w0, xb->qs[lane * 2], 0);
        dot = dp4a((int)w1, xb->qs[lane * 2 + 1], dot);

        acc += d * (float)sc * xb->d * (float)dot;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (tid == 0) {
        if (bias != nullptr) acc += load_scalar(bias, row, dtype_id);
        store_scalar(Y, row, acc, dtype_id);
    }
}
"""

_DTYPE_TO_ID = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}

_QTYPE_META = {
    gguf.GGMLQuantizationType.Q4_K: ("gemv_q4_k", 256, 144),
    gguf.GGMLQuantizationType.Q5_K: ("gemv_q5_k", 256, 176),
    gguf.GGMLQuantizationType.Q6_K: ("gemv_q6_k", 256, 210),
    gguf.GGMLQuantizationType.Q8_0: ("gemv_q8_0", 32, 34),
    gguf.GGMLQuantizationType.IQ4_XS: ("gemv_iq4_xs", 256, 136),
}

_initialized = False
_available = False
_cuda = None
_modules = {}   # device_index -> cuModule handle (kept alive)
_kernels = {}   # device_index -> {name: cuFunction}


def _find_and_load_libs():
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if sys.platform == "win32":
        candidates = sorted(glob.glob(os.path.join(torch_lib, "nvrtc64_*.dll")))
        if not candidates:
            return None, None
        nvrtc = ctypes.WinDLL(candidates[-1])
        cuda = ctypes.WinDLL("nvcuda.dll")
    else:
        candidates = sorted(glob.glob(os.path.join(torch_lib, "libnvrtc.so*")))
        if not candidates:
            candidates = ["libnvrtc.so"]
        nvrtc = ctypes.CDLL(candidates[0])
        cuda = ctypes.CDLL("libcuda.so.1")

    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    return nvrtc, cuda


def _compile_for_device(device_idx):
    global _initialized, _available, _cuda
    if device_idx in _kernels:
        return _kernels[device_idx]

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        _initialized = True
        _available = False
        return None

    major, minor = torch.cuda.get_device_capability(device_idx)
    if (major, minor) < (6, 1):
        _initialized = True
        _available = False
        return None

    try:
        nvrtc, cuda = _find_and_load_libs()
        if nvrtc is None or cuda is None:
            _initialized = True
            _available = False
            return None

        _cuda = cuda
        # Ensure CUDA primary context is active on this device
        _ = torch.empty(1, device=torch.device("cuda", device_idx))

        mod = ctypes.c_void_p()
        # Prefer native CUBIN (sm_XX) to avoid driver PTX version mismatches, fallback to PTX
        loaded = False
        for use_cubin in (True, False):
            prog = ctypes.c_void_p()
            if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _CUDA_GEMV_SRC.encode("utf-8"), b"ggml_gemv.cu", 0, None, None) != 0:
                continue
            arch = f"--gpu-architecture={'sm' if use_cubin else 'compute'}_{major}{minor}".encode("utf-8")
            opts = (ctypes.c_char_p * 2)(arch, b"--use_fast_math")
            res = nvrtc.nvrtcCompileProgram(prog, 2, opts)
            if res != 0:
                log_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                buf = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, buf)
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                logging.debug(f"ComfyUI-GGUF: NVRTC compile ({arch.decode()}) failed: {buf.value.decode()}")
                continue

            sz = ctypes.c_size_t()
            if use_cubin:
                nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
                binary = ctypes.create_string_buffer(sz.value)
                nvrtc.nvrtcGetCUBIN(prog, binary)
            else:
                nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
                binary = ctypes.create_string_buffer(sz.value)
                nvrtc.nvrtcGetPTX(prog, binary)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            if cuda.cuModuleLoadData(ctypes.byref(mod), binary) == 0:
                loaded = True
                break

        if not loaded:
            _initialized = True
            _available = False
            return None

        fns = {}
        for name in ("quantize_q8_1", "gemv_q4_k", "gemv_q5_k", "gemv_q6_k", "gemv_q8_0", "gemv_q8_0_m8", "gemv_iq4_xs"):
            fn = ctypes.c_void_p()
            if cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")) != 0:
                _initialized = True
                _available = False
                return None
            fns[name] = fn

        _modules[device_idx] = mod
        _kernels[device_idx] = fns
        _initialized = True
        _available = True
        logging.info(f"ComfyUI-GGUF: Loaded NVRTC CUDA __dp4a GEMV kernels (sm_{major}{minor})")
        return fns
    except Exception as e:
        logging.debug(f"ComfyUI-GGUF: NVRTC CUDA GEMV unavailable: {e}")
        _initialized = True
        _available = False
        return None


def fused_ggml_gemv_cuda(x, qdata, qtype, oshape, bias=None):
    """Fused NVRTC CUDA __dp4a M=1 GEMV for GGML quantized weights.

    Returns output tensor matching x.shape[:-1] + (N,) and x.dtype, or None to
    fall back to Triton GEMV / PyTorch dequant.
    """
    if _initialized and not _available:
        return None
    meta = _QTYPE_META.get(qtype)
    if meta is None or not x.is_cuda or not qdata.is_cuda:
        return None
    dtype_id = _DTYPE_TO_ID.get(x.dtype)
    if dtype_id is None or len(oshape) != 2:
        return None

    N, K = oshape
    if x.shape[-1] != K:
        return None
    M = x.numel() // K
    if M < 1:
        return None
    if M > 1 and not (qtype == gguf.GGMLQuantizationType.Q8_0 and M <= 8):
        return None
    kernel_name, block_size, type_size = meta
    if K % block_size != 0:
        return None
    if qdata.numel() != (N * K // block_size) * type_size:
        return None

    fns = _compile_for_device(x.device.index)
    if fns is None:
        return None

    x_flat = x.reshape(M, K)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    if not qdata.is_contiguous():
        qdata = qdata.contiguous()

    bias_ptr = 0
    if bias is not None:
        if bias.dtype != x.dtype or not bias.is_contiguous():
            bias = bias.to(dtype=x.dtype).contiguous()
        bias_ptr = bias.data_ptr()

    q8_buf = torch.empty(M * (K // 32) * 40, dtype=torch.uint8, device=x.device)
    out = torch.empty((*x.shape[:-1], N), dtype=x.dtype, device=x.device)

    stream = torch.cuda.current_stream(x.device).cuda_stream

    # 1. Quantize x[M, K] -> Q8_1[M, K/32]
    p_x = ctypes.c_uint64(x_flat.data_ptr())
    p_q8 = ctypes.c_uint64(q8_buf.data_ptr())
    p_K = ctypes.c_int(K)
    p_dt = ctypes.c_int(dtype_id)
    args1 = (ctypes.c_void_p * 4)(
        ctypes.addressof(p_x), ctypes.addressof(p_q8),
        ctypes.addressof(p_K), ctypes.addressof(p_dt),
    )
    if _cuda.cuLaunchKernel(fns["quantize_q8_1"], K // 32, M, 1, 32, 1, 1, 0, stream, args1, None) != 0:
        return None

    # 2. Launch __dp4a GEMV (1 warp per row, 4 rows per CTA)
    p_W = ctypes.c_uint64(qdata.data_ptr())
    p_Y = ctypes.c_uint64(out.data_ptr())
    p_bias = ctypes.c_uint64(bias_ptr)
    p_N = ctypes.c_int(N)
    p_nb = ctypes.c_int(K // block_size)
    rows_per_cta = 4
    grid_x = (N + rows_per_cta - 1) // rows_per_cta
    if M > 1:
        p_M = ctypes.c_int(M)
        args2 = (ctypes.c_void_p * 8)(
            ctypes.addressof(p_W), ctypes.addressof(p_q8), ctypes.addressof(p_Y),
            ctypes.addressof(p_bias), ctypes.addressof(p_N), ctypes.addressof(p_nb),
            ctypes.addressof(p_dt), ctypes.addressof(p_M),
        )
        if _cuda.cuLaunchKernel(fns["gemv_q8_0_m8"], grid_x, 1, 1, 32, rows_per_cta, 1, 0, stream, args2, None) != 0:
            return None
    else:
        args2 = (ctypes.c_void_p * 7)(
            ctypes.addressof(p_W), ctypes.addressof(p_q8), ctypes.addressof(p_Y),
            ctypes.addressof(p_bias), ctypes.addressof(p_N), ctypes.addressof(p_nb),
            ctypes.addressof(p_dt),
        )
        if _cuda.cuLaunchKernel(fns[kernel_name], grid_x, 1, 1, 32, rows_per_cta, 1, 0, stream, args2, None) != 0:
            return None

    return out
