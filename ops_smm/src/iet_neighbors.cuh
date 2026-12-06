#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace {

template <typename index_t, int threads, int items>
__global__ void propagate_candidates_kernel(
    const index_t* direct, const index_t* ranked, int* output,
    int tokens, int k, int k1, int k2, int kout, int radix_bits) {
    using Sort = cub::BlockRadixSort<unsigned, threads, items>;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
        unsigned tail[threads];
    } temp;

    const int row = blockIdx.x;
    const int group_offset = (row / tokens) * tokens;
    const int tid = threadIdx.x;
    // Encode the upstream -1 padding as zero and keep a separate sort sentinel.
    const unsigned sentinel = tokens + 1;
    unsigned values[items];
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = tid * items + i;
        unsigned value = sentinel;
        if (slot < k) {
            value = static_cast<unsigned>(direct[row * k + slot] + 1);
        } else if (slot < k + k1 * k2) {
            const int hop = slot - k;
            const auto neighbor = ranked[row * k1 + hop / k2];
            CUDA_KERNEL_ASSERT(neighbor >= 0 && neighbor < tokens);
            if (neighbor >= 0 && neighbor < tokens) {
                value = static_cast<unsigned>(
                    ranked[(group_offset + neighbor) * k1 + hop % k2] + 1);
            }
        }
        values[i] = value;
    }

    Sort(temp.sort).Sort(values, 0, radix_bits);
    __syncthreads();
    temp.tail[tid] = values[items - 1];
    __syncthreads();
    unsigned previous = tid == 0 ? sentinel : temp.tail[tid - 1];
    int unique[items];
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        unique[i] = values[i] != sentinel && values[i] != previous;
        previous = values[i];
    }

    __syncthreads();
    int positions[items];
    int count;
    Scan(temp.scan).InclusiveSum(unique, positions, count);
    int* row_output = output + row * kout;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        if (unique[i] && positions[i] <= kout) {
            row_output[positions[i] - 1] = static_cast<int>(values[i]) - 1;
        }
    }
    for (int slot = count + tid; slot < kout; slot += threads) {
        row_output[slot] = -1;
    }
}

template <typename index_t>
void launch_propagation(const at::Tensor& direct, const at::Tensor& ranked,
                        at::Tensor& output, int k2) {
    const int tokens = direct.size(1);
    const int rows = direct.size(0) * tokens;
    const int k = direct.size(2);
    const int k1 = ranked.size(2);
    const int kout = output.size(2);
    const int width = k + k1 * k2;
    int radix_bits = 0;
    for (unsigned value = tokens + 1; value; value >>= 1) {
        ++radix_bits;
    }
    const auto* direct_ptr = direct.data_ptr<index_t>();
    const auto* ranked_ptr = ranked.data_ptr<index_t>();
    auto* output_ptr = output.data_ptr<int>();
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (width <= 256) {
        propagate_candidates_kernel<index_t, 64, 4><<<rows, 64, 0, stream>>>(
            direct_ptr, ranked_ptr, output_ptr, tokens, k, k1, k2, kout, radix_bits);
    } else {
        propagate_candidates_kernel<index_t, 128, 4><<<rows, 128, 0, stream>>>(
            direct_ptr, ranked_ptr, output_ptr, tokens, k, k1, k2, kout, radix_bits);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor IET_propagate_candidates_cuda(
    const at::Tensor& direct, const at::Tensor& ranked, int64_t k2, int64_t kout) {
    TORCH_CHECK(direct.dim() == 3 && ranked.dim() == 3, "Expected [batch_heads, tokens, candidates]");
    TORCH_CHECK(direct.is_cuda() && direct.device() == ranked.device() &&
                direct.is_contiguous() && ranked.is_contiguous() &&
                direct.scalar_type() == ranked.scalar_type() &&
                (direct.scalar_type() == at::kInt || direct.scalar_type() == at::kLong) &&
                direct.size(0) == ranked.size(0) && direct.size(1) == ranked.size(1),
                "Candidate inputs must be contiguous CUDA tensors with matching groups, tokens, and integer dtype");
    const int64_t k = direct.size(2);
    const int64_t k1 = ranked.size(2);
    TORCH_CHECK(k > 0 && k <= 512 && k1 <= 512 && k2 > 0 && k2 <= k1 &&
                k + k1 * k2 <= 512 && kout > 0 && kout <= k + k1 * k2,
                "Candidate width must fit the fused propagation kernel (at most 512 entries)");
    const int64_t rows = direct.numel() / k;
    TORCH_CHECK(rows <= INT_MAX / std::max({k, k1, kout}) && direct.size(1) < INT_MAX - 1,
                "Candidate shape exceeds CUDA launch limits");
    const c10::cuda::CUDAGuard guard(direct.device());
    auto output = at::empty({direct.size(0), direct.size(1), kout}, direct.options().dtype(at::kInt));
    if (rows == 0) {
        return output;
    }
    if (direct.scalar_type() == at::kInt) {
        launch_propagation<int>(direct, ranked, output, k2);
    } else {
        launch_propagation<int64_t>(direct, ranked, output, k2);
    }
    return output;
}

}  // namespace
