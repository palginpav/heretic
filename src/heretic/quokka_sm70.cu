// SPDX-License-Identifier: AGPL-3.0-or-later
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr int dim = 128;
constexpr int columns = 32;
constexpr int row_groups = 4;
constexpr int rows_per_group = dim / row_groups;

// Four warps per block handle 32 adjacent value columns. Each warp owns 32
// state rows and accesses the matrix with coalesced loads and stores.
__global__ void gdn_decode(const half* q, const half* k, const half* v,
                           const float* g, const half* beta, const float* state,
                           half* out, float* next) {
    const size_t head = blockIdx.x / (dim / columns);
    const int column = (blockIdx.x % (dim / columns)) * columns + threadIdx.x;
    const int group = threadIdx.y;
    const int row0 = group * rows_per_group;
    const int row = row0 + threadIdx.x;
    const size_t vector = head * dim;
    const size_t matrix = head * dim * dim;

    __shared__ float q_norm[dim];
    __shared__ float k_norm[dim];
    __shared__ float q_sq[dim];
    __shared__ float k_sq[dim];
    __shared__ float partial[row_groups][columns];

    const float q_raw = __half2float(q[vector + row]);
    const float k_raw = __half2float(k[vector + row]);
    q_sq[row] = q_raw * q_raw;
    k_sq[row] = k_raw * k_raw;
    __syncthreads();
    for (int stride = dim / 2; stride > 0; stride /= 2) {
        if (row < stride) {
            q_sq[row] += q_sq[row + stride];
            k_sq[row] += k_sq[row + stride];
        }
        __syncthreads();
    }
    q_norm[row] = (q_raw * rsqrtf(q_sq[0] + 1e-6f)) / sqrtf(float(dim));
    k_norm[row] = k_raw * rsqrtf(k_sq[0] + 1e-6f);
    __syncthreads();

    const float decay = expf(g[head]);
    float decayed[rows_per_group];
    float memory = 0.0f;
    #pragma unroll
    for (int index = 0; index < rows_per_group; ++index) {
        const int r = row0 + index;
        decayed[index] = state[matrix + r * dim + column] * decay;
        memory += decayed[index] * k_norm[r];
    }
    partial[group][threadIdx.x] = memory;
    __syncthreads();
    memory = 0.0f;
    #pragma unroll
    for (int i = 0; i < row_groups; ++i) {
        memory += partial[i][threadIdx.x];
    }
    const float delta = (__half2float(v[vector + column]) - memory) * __half2float(beta[head]);
    // All warps must have read the first reduction before reusing shared memory.
    __syncthreads();

    float output = 0.0f;
    #pragma unroll
    for (int index = 0; index < rows_per_group; ++index) {
        const int r = row0 + index;
        // Match the separate FP32 multiply and addition in the reference rule.
        const float updated = __fadd_rn(decayed[index], __fmul_rn(k_norm[r], delta));
        next[matrix + r * dim + column] = updated;
        output += updated * q_norm[r];
    }
    partial[group][threadIdx.x] = output;
    __syncthreads();
    if (group == 0) {
        output = 0.0f;
        #pragma unroll
        for (int i = 0; i < row_groups; ++i) {
            output += partial[i][threadIdx.x];
        }
        out[vector + column] = __float2half_rn(output);
    }
}

__global__ void conv_decode(const half* x, half* state, const half* weight,
                            half* out, size_t count, int channels) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    half* history = state + index * 4;
    const half* filter = weight + (index % channels) * 4;
    const half a = history[1];
    const half b = history[2];
    const half c = history[3];
    const half d = x[index];
    history[0] = a;
    history[1] = b;
    history[2] = c;
    history[3] = d;
    const float sum = __half2float(a) * __half2float(filter[0])
                    + __half2float(b) * __half2float(filter[1])
                    + __half2float(c) * __half2float(filter[2])
                    + __half2float(d) * __half2float(filter[3]);
    // PyTorch conv1d rounds its FP32 accumulator to FP16 before SiLU.
    const float z = __half2float(__float2half_rn(sum));
    out[index] = __float2half_rn(z / (1.0f + expf(-z)));
}
}  // namespace

extern "C" int quokka_gdn(const half* q, const half* k, const half* v,
                           const float* g, const half* beta, const float* state,
                           half* out, float* next, int batch, int heads,
                           cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || size_t(batch) * heads > 536870911) {
        return cudaErrorInvalidValue;
    }
    gdn_decode<<<batch * heads * (dim / columns), dim3(columns, row_groups), 0, stream>>>(
        q, k, v, g, beta, state, out, next);
    return cudaGetLastError();
}

extern "C" int quokka_conv(const half* x, half* state, const half* weight,
                            half* out, int batch, int channels, cudaStream_t stream) {
    if (batch <= 0 || channels <= 0) {
        return cudaErrorInvalidValue;
    }
    constexpr int threads = 128;
    const size_t count = size_t(batch) * channels;
    const size_t blocks = (count + threads - 1) / threads;
    if (blocks > 2147483647) {
        return cudaErrorInvalidValue;
    }
    conv_decode<<<blocks, threads, 0, stream>>>(x, state, weight, out, count, channels);
    return cudaGetLastError();
}
