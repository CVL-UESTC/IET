#pragma once

#include <c10/cuda/CUDAGuard.h>

namespace {

template <typename scalar_t, int channels_per_lane>
__global__ void iet_av_kernel(
    const scalar_t* __restrict__ attention, const scalar_t* __restrict__ values,
    const int* __restrict__ indices, scalar_t* __restrict__ output,
    int queries, int keys, int candidates, int head_dim, int output_heads,
    int64_t value_group_stride, int64_t value_token_stride) {
    constexpr int lanes_per_query = channels_per_lane == 4 ? 16 : 32;
    const int query = blockIdx.x * (blockDim.x / lanes_per_query) + threadIdx.x / lanes_per_query;
    const int group = blockIdx.y;
    if (query >= queries) {
        return;
    }

    const int64_t start = (static_cast<int64_t>(group) * queries + query) * candidates;
    const scalar_t* group_values = values + group * value_group_stride;
    int64_t output_row = static_cast<int64_t>(group) * queries + query;
    if (output_heads > 0) {
        output_row = (static_cast<int64_t>(group / output_heads) * queries + query)
                     * output_heads + group % output_heads;
    }

    const int lane = threadIdx.x % lanes_per_query;
    for (int d = lane * channels_per_lane; d < head_dim; d += lanes_per_query * channels_per_lane) {
        if constexpr (channels_per_lane == 4) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int slot = 0; slot < candidates; ++slot) {
                const int key = indices[start + slot];
                if (key >= 0 && key < keys) {
                    const float weight = attention[start + slot];
                    const auto* row = reinterpret_cast<const float4*>(group_values + key * value_token_stride);
                    const float4 value = row[d / 4];
                    acc.x = fmaf(weight, value.x, acc.x);
                    acc.y = fmaf(weight, value.y, acc.y);
                    acc.z = fmaf(weight, value.z, acc.z);
                    acc.w = fmaf(weight, value.w, acc.w);
                }
            }
            reinterpret_cast<float4*>(output + output_row * head_dim)[d / 4] = acc;
        } else {
            float acc = 0.f;
            for (int slot = 0; slot < candidates; ++slot) {
                const int key = indices[start + slot];
                if (key >= 0 && key < keys) {
                    acc = fmaf(smm_to_float(attention[start + slot]),
                               smm_to_float(group_values[key * value_token_stride + d]), acc);
                }
            }
            output[output_row * head_dim + d] = smm_from_float<scalar_t>(acc);
        }
    }
}

at::Tensor iet_av_forward(
    const at::Tensor& attention, const at::Tensor& values, const at::Tensor& indices,
    int64_t output_heads) {
    TORCH_CHECK(attention.is_cuda() && attention.device() == values.device() &&
                attention.device() == indices.device(), "AV inputs must share a CUDA device");
    TORCH_CHECK(attention.dim() == 3 && values.dim() == 3 && indices.dim() == 3,
                "AV inputs must be rank 3");
    TORCH_CHECK(attention.sizes() == indices.sizes() && attention.size(0) == values.size(0),
                "AV input shapes must match");
    TORCH_CHECK(attention.is_contiguous() && indices.is_contiguous() && values.stride(2) == 1,
                "AV inputs must be contiguous along the last dimension");
    TORCH_CHECK(attention.scalar_type() == values.scalar_type() && indices.scalar_type() == at::kInt,
                "AV inputs must have matching floating dtypes and int32 indices");
    TORCH_CHECK(values.scalar_type() == at::kFloat || values.scalar_type() == at::kHalf,
                "AV supports float32 and float16");
    TORCH_CHECK(output_heads >= 0 && (output_heads == 0 || attention.size(0) % output_heads == 0),
                "AV output heads must divide the number of input groups");
    TORCH_CHECK(attention.size(0) <= 65535 && attention.size(1) <= INT_MAX - 7 &&
                attention.size(2) <= INT_MAX && values.size(1) <= INT_MAX &&
                values.size(2) <= INT_MAX - 64, "AV shape exceeds CUDA launch limits");

    const c10::cuda::CUDAGuard guard(attention.device());
    const int groups = attention.size(0);
    const int queries = attention.size(1);
    const int keys = values.size(1);
    const int candidates = attention.size(2);
    const int head_dim = values.size(2);
    auto output = output_heads == 0
        ? at::empty({groups, queries, head_dim}, values.options())
        : at::empty({groups / output_heads, queries, output_heads * head_dim}, values.options());
    if (output.numel() == 0) {
        return output;
    }
    constexpr int threads = 128;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 scalar_grid((queries + 3) / 4, groups);
    if (values.scalar_type() == at::kHalf) {
        iet_av_kernel<__half, 1><<<scalar_grid, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(attention.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(values.data_ptr<at::Half>()), indices.data_ptr<int>(),
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()), queries, keys, candidates,
            head_dim, output_heads, values.stride(0), values.stride(1));
    } else if (head_dim % 4 == 0 && values.stride(0) % 4 == 0 && values.stride(1) % 4 == 0 &&
               reinterpret_cast<uintptr_t>(values.data_ptr<float>()) % 16 == 0) {
        const dim3 vector_grid((queries + 7) / 8, groups);
        iet_av_kernel<float, 4><<<vector_grid, threads, 0, stream>>>(
            attention.data_ptr<float>(), values.data_ptr<float>(), indices.data_ptr<int>(),
            output.data_ptr<float>(), queries, keys, candidates, head_dim, output_heads,
            values.stride(0), values.stride(1));
    } else {
        iet_av_kernel<float, 1><<<scalar_grid, threads, 0, stream>>>(
            attention.data_ptr<float>(), values.data_ptr<float>(), indices.data_ptr<int>(),
            output.data_ptr<float>(), queries, keys, candidates, head_dim, output_heads,
            values.stride(0), values.stride(1));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

template <typename scalar_t>
__global__ void iet_cascade_multiply_add_kernel(
    scalar_t* attention, const scalar_t* previous, int64_t count, float eps) {
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset < count) {
        // Round the product to the tensor dtype before applying epsilon.
        const scalar_t product = smm_from_float<scalar_t>(
            __fmul_rn(smm_to_float(attention[offset]), smm_to_float(previous[offset])));
        attention[offset] = smm_from_float<scalar_t>(__fadd_rn(smm_to_float(product), eps));
    }
}

void IET_cascade_multiply_add_cuda(at::Tensor attention, const at::Tensor& previous, double eps) {
    const int64_t count = attention.numel();
    TORCH_CHECK(attention.is_cuda() && attention.device() == previous.device() &&
                attention.scalar_type() == previous.scalar_type() &&
                attention.sizes() == previous.sizes() && attention.is_contiguous() &&
                previous.is_contiguous() && !attention.is_alias_of(previous),
                "Cascade inputs must be separate, contiguous CUDA tensors with matching shape and dtype");
    TORCH_CHECK(attention.scalar_type() == at::kFloat || attention.scalar_type() == at::kHalf,
                "Cascade supports float32 and float16");
    TORCH_CHECK(count <= INT_MAX, "Cascade shape exceeds CUDA launch limits");
    if (count == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(attention.device());
    constexpr int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (attention.scalar_type() == at::kFloat) {
        iet_cascade_multiply_add_kernel<<<blocks, threads, 0, stream>>>(
            attention.data_ptr<float>(), previous.data_ptr<float>(), count, static_cast<float>(eps));
    } else {
        iet_cascade_multiply_add_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__half*>(attention.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(previous.data_ptr<at::Half>()), count, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
