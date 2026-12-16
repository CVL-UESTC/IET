#include <ATen/Parallel.h>
#include <optional>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>
#include "attention.h"
#include "propagate.h"

using at::Tensor;

static void check_input(const Tensor& t, at::ScalarType dtype, int ndim) {
    TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.scalar_type() == dtype &&
                t.dim() == ndim && !t.requires_grad(),
                "IET CPU inference expects contiguous CPU tensors without gradients");
}

// The previous probabilities are private scratch space for this forward.
// Reuse them after each row is consumed, whenever the width stays the same.
static std::tuple<Tensor, Tensor, Tensor> forward(
        const Tensor& qkv, std::optional<Tensor> idx, std::optional<Tensor> prev,
        std::optional<Tensor> rpi, int heads, int height, int width, int local, int sparse,
        int dilation, int keep, float eps) {
    const auto indices = idx.value_or(Tensor{});
    const auto previous = prev.value_or(Tensor{});
    const auto bias = rpi.value_or(Tensor{});
    check_input(qkv, at::kFloat, 4);
    const auto groups = qkv.size(1), n = qkv.size(2), dim = qkv.size(3);
    TORCH_CHECK(qkv.size(0) == 3 && heads > 0 && groups > 0 && groups % heads == 0 &&
                n == int64_t(height) * width && groups * n <= INT_MAX && dim > 0 && dim <= 256,
                "Invalid IET CPU QKV shape");
    TORCH_CHECK(local > 0 && sparse > 0 && local % 2 && sparse % 2 && dilation > 0 &&
                std::min(height, width) >= std::max<int64_t>(local, int64_t(sparse) * dilation),
                "Invalid IET CPU neighborhood");
    const bool dense = !indices.defined();
    if (!dense) {
        check_input(indices, at::kInt, 3);
        TORCH_CHECK(indices.size(0) == groups && indices.size(1) == n, "Invalid IET CPU candidates");
    }
    const int64_t count = dense ? int64_t(local)*local + int64_t(sparse)*sparse : indices.size(2);
    TORCH_CHECK(count <= INT_MAX && keep > 0 && keep <= count, "Invalid IET CPU top-k");
    if (previous.defined()) {
        check_input(previous, dense ? at::kHalf : at::kFloat, 3);
        TORCH_CHECK(previous.sizes() == at::IntArrayRef({groups,n,count}), "Invalid IET CPU probabilities");
    }
    if (bias.defined()) {
        check_input(bias, at::kFloat, 2);
        TORCH_CHECK(bias.size(0) == heads && bias.size(1) == int64_t(local)*local,
                    "Invalid relative position bias");
    }
    auto output = at::empty({groups/heads,n,heads*dim}, qkv.options());
    const bool save_dense = dense && keep == count;
    auto prob = keep == count && previous.defined() ? previous :
        at::empty({groups,n,keep},qkv.options().dtype(save_dense ? at::kHalf : at::kFloat));
    auto pruned = keep == count ? indices : at::empty({groups,n,keep},qkv.options().dtype(at::kInt));
    const auto q = qkv.data_ptr<float>();
    const auto stride = qkv.stride(0);
    run_attention({q, q+stride, q+2*stride,
                   bias.defined() ? bias.data_ptr<float>() : nullptr,
                   !dense && previous.defined() ? previous.data_ptr<float>() : nullptr,
                   dense ? nullptr : indices.data_ptr<int>(),
                   dense && previous.defined() ? static_cast<const unsigned short*>(previous.data_ptr()) : nullptr,
                   save_dense ? static_cast<unsigned short*>(prob.data_ptr()) : nullptr,
                   output.data_ptr<float>(), save_dense ? nullptr : prob.data_ptr<float>(),
                   keep == count ? nullptr : pruned.data_ptr<int>(),
                   int(groups), heads, height, width, int(dim), local, sparse, dilation,
                   int(count), keep, at::get_num_threads(), eps});
    return {output, prob, pruned};
}

static Tensor neighbors(const Tensor& direct, const Tensor& ranked, int k2, int kout) {
    check_input(direct, at::kInt, 3);
    check_input(ranked, at::kInt, 3);
    const auto g = direct.size(0), n = direct.size(1), k = direct.size(2), k1 = ranked.size(2);
    TORCH_CHECK(ranked.size(0) == g && ranked.size(1) == n && g*n <= INT_MAX &&
                n > 0 && g > 0 && k2 > 0 && k2 <= k1 && k1 <= INT_MAX && k <= INT_MAX &&
                kout > 0 && kout <= k+k1*k2, "Invalid IET CPU propagation dimensions");
    auto out = at::empty({g,n,kout},direct.options());
    propagate(direct.data_ptr<int>(), ranked.data_ptr<int>(), out.data_ptr<int>(),
              int(g*n), int(n), int(k), int(k1), k2, kout, at::get_num_threads());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention", &forward, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("propagate", &neighbors, pybind11::call_guard<pybind11::gil_scoped_release>());
}
