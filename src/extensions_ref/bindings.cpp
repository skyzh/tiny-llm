// Copyright © 2023-2024 Apple Inc.

#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include "mlx/transforms.h"
#include "src/mlp_qmm_m64.h"
#include "src/week2_bf16_history.h"
#include "tiny_llm_ext.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
    m.doc() = "tiny-llm extensions for MLX";

    nb::class_<tiny_llm_ext_ref::DecodePackTurn>(m, "_DecodePackTurn")
        .def("_retire", &tiny_llm_ext_ref::DecodePackTurn::retire);
    m.def("_new_decode_pack_turn", [] { return std::make_shared<tiny_llm_ext_ref::DecodePackTurn>(); });
    m.def("_paged_attention_with_decode_pack", &tiny_llm_ext_ref::paged_attention_with_decode_pack,
          "query"_a, "key_root"_a, "value_root"_a, "block_table"_a, "context_lens"_a,
          "scale"_a, "is_causal"_a, "pages"_a, "layer"_a, "turn"_a);

    m.def("load_library", &tiny_llm_ext_ref::load_library, "path"_a);
    m.def("_try_week1_sampled_head", &tiny_llm_ext_ref::try_week1_sampled_head, "normalized"_a, "weight"_a,
          nb::call_guard<nb::gil_scoped_release>());
    m.def("_try_week2_bf16_history_scores", &tiny_llm_ext_ref::try_week2_bf16_history_scores,
          "query"_a, "key"_a, "value"_a, "mask"_a = nb::none(), nb::call_guard<nb::gil_scoped_release>());
    m.def("_week2_bf16_history_values", &tiny_llm_ext_ref::week2_bf16_history_values, "value"_a, "weights"_a);

    m.def("_submit_decode_prefix_if_ordinary", [](const mx::array &root) {
        if (root.is_tracer() || !root.has_primitive() ||
            root.status() != mx::array::Status::unscheduled ||
            root.primitive().device() != mx::Device::gpu) {
            return false;
        }
        mx::async_eval({root});
        return true;
    }, nb::call_guard<nb::gil_scoped_release>());

    m.def("quantized_matmul", &tiny_llm_ext_ref::quantized_matmul, "scales"_a, "biases"_a, "group_size"_a, "bits"_a,
          "a"_a, "b"_a, "transpose_b"_a = false, "use_simdgroup"_a = true, "use_split_k"_a = false,
          "stream"_a = nb::none(),
          R"(
        Quantized matmul layer

        Args:
            scales (array): Scaling factors for ``a``.
            biases (array): Biases for ``a``.
            group_size (int): Group size for ``a``.
            bits (int): Number of bits for ``a``.
            a (array): Input array.
            b (array): Input array.
            transpose_b (bool): Whether to transpose ``b`` before multiplication.

        Returns:
            array: ``a * b``
      )");
    m.def("quantized_embedding", &tiny_llm_ext_ref::quantized_embedding, "indices"_a, "scales"_a, "biases"_a,
          "weight"_a, "group_size"_a, "bits"_a, "stream"_a = nb::none());
    m.def("rms_norm", &tiny_llm_ext_ref::rms_norm, "x"_a, "weight"_a, "eps"_a, "stream"_a = nb::none());
    m.def("rope", &tiny_llm_ext_ref::rope, "x"_a, "offsets"_a, "dims"_a, "base"_a, "traditional"_a = false,
          "stream"_a = nb::none());
    m.def("_qk_norm_rope4", &tiny_llm_ext_ref::_qk_norm_rope4, "normalized"_a, "offsets"_a, "dims"_a, "base"_a,
          "traditional"_a = false, "stream"_a = nb::none());
    m.def("swiglu", &tiny_llm_ext_ref::swiglu, "gate"_a, "up"_a, "stream"_a = nb::none());
    m.def("decode_attention", &tiny_llm_ext_ref::decode_attention, "query"_a, "key"_a, "value"_a, "mask"_a, "scale"_a,
          "is_causal"_a, "has_mask"_a, "num_heads"_a, "num_kv_heads"_a, "stream"_a = nb::none());
    m.def("_decode_attention_online", &tiny_llm_ext_ref::_decode_attention_online, "query"_a, "key"_a,
          "value"_a, "mask"_a, "scale"_a, "is_causal"_a, "has_mask"_a, "num_heads"_a,
          "num_kv_heads"_a, "stream"_a = nb::none());
    m.def("_dense_attention_prefill_mma", &tiny_llm_ext_ref::_dense_attention_prefill_mma, "query"_a, "key"_a,
          "value"_a, "mask"_a, "scale"_a, "is_causal"_a, "has_mask"_a, "num_heads"_a, "num_kv_heads"_a,
          "stream"_a = nb::none());
    m.def("_dense_attention_prefill_mma_batch_mask", &tiny_llm_ext_ref::_dense_attention_prefill_mma_batch_mask,
          "query"_a, "key"_a, "value"_a, "mask"_a, "scale"_a, "is_causal"_a, "has_mask"_a, "num_heads"_a,
          "num_kv_heads"_a, "stream"_a = nb::none());
    m.def("paged_cache_update", &tiny_llm_ext_ref::paged_cache_update, "pages"_a, "values"_a, "page_id"_a, "start"_a,
          "stream"_a = nb::none());
    m.def("_try_grouped_paged_cache_update", &tiny_llm_ext_ref::try_grouped_paged_cache_update,
          "key_pages"_a, "value_pages"_a, "keys"_a, "values"_a, "records"_a,
          nb::call_guard<nb::gil_scoped_release>());
    m.def("paged_attention", &tiny_llm_ext_ref::paged_attention, "query"_a, "key_pages"_a, "value_pages"_a,
          "block_table"_a, "context_lens"_a, "scale"_a = 1.0, "is_causal"_a = false, "num_kv_heads"_a, "num_heads"_a,
          "stream"_a = nb::none(), R"(
        Paged attention layer

        Args:
            query (array): Query array with shape [B * H_q, L, D].
            key_pages (array): Key page storage with shape [P, H_kv, page_size, D].
            value_pages (array): Value page storage with shape [P, H_kv, page_size, D].
            block_table (array): Physical page ids with shape [B, max_pages].
            context_lens (array): Valid context length for each request.
            scale (float): Scaling factor.
            is_causal (bool): Enable causal masking.

        Q, K, V, and output preserve bfloat16 on the optimized GPU paths.
        Scores and online-softmax accumulation use float32.

        Returns:
            array: ``softmax(query @ paged_key.T * scale) @ paged_value``
      )");
    m.def("_try_mlp_qmm_m64",&tiny_llm_ext_ref::_try_mlp_qmm_m64,"a"_a,"w"_a,"scales"_a,"biases"_a,"group_size"_a,"bits"_a,"stream"_a=nb::none());
    m.def("_mlp_qmm_m64_route_counts",&tiny_llm_ext_ref::_mlp_qmm_m64_route_counts);
    m.def("_mlp_qmm_m64_pipeline_state",&tiny_llm_ext_ref::_mlp_qmm_m64_pipeline_state);
}
