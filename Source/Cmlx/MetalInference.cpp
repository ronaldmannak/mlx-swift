// Copyright © 2026 PicoMLX. All rights reserved.

#if defined(__APPLE__)
#include "include/metal_warmup.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/c/private/array.h"
#include "mlx/compile.h"
#include "mlx/config.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace {
using namespace mlx::core;

// Match the two dispatches in scaled_dot_product_attention.cpp. The 64x32
// tile is only valid with the NAX template.
void attention(metal::Device& d, bool masked, bool alignQ, bool alignK) {
  const bool off = false, causal = !masked;
  // Match SDPA function constant 304 even when the kernel name omits the size.
  const int window = -1;
  metal::MTLFCList constants = {
      {&alignQ, MTL::DataTypeBool, 200},
      {&alignK, MTL::DataTypeBool, 201},
      {&masked, MTL::DataTypeBool, 300},
      {&causal, MTL::DataTypeBool, 301},
      {&off, MTL::DataTypeBool, 302},
      {&off, MTL::DataTypeBool, 303},
      {&window, MTL::DataTypeInt, 304}};
  array half(0, float16), mask(0, masked ? bool_ : float16);
  const bool nax = metal::is_nax_available();
  auto name = fmt::format(
      "steel_attention_float16_bq{}_bk{}_bd128_bv128_wm4_wn1_mask{}",
      nax ? 64 : 32,
      nax ? 32 : 16,
      masked ? "bool_" : "float16");
  auto hash = fmt::format(
      "{}_align_Q_{}_align_K_{}_has_mask_{}_do_causal_{}"
      "_has_sinks_n_save_lse_n_window_n",
      name,
      alignQ ? 't' : 'n',
      alignK ? 't' : 'n',
      masked ? 't' : 'n',
      causal ? 't' : 'n');
  if (nax) {
    get_steel_attention_nax_kernel(
        d, name, hash, constants, half, 64, 32, 128, 128, 4, 1, mask, false);
  } else {
    get_steel_attention_kernel(
        d, name, hash, constants, half, 32, 16, 128, 128, 4, 1, mask);
  }
}

// Compile through MLX's own JIT generators on private devices. Only Metal's
// compiler cache is shared. Never insert a guessed specialization into MLX's
// live cache or take its compilation lock during model loading.
void prepare(metal::Device& d, unsigned group) {
  switch (group) {
    case 0: {
      array half(0, float16), single(0, float32);
      get_copy_kernel(d, "v_copyfloat16float32", half, single);
      get_copy_kernel(d, "v_copyfloat32float32", single, single);
      get_copy_kernel(d, "v_copybfloat16float16", array(0, bfloat16), half);
      get_copy_kernel(d, "v_copyfloat32float16", single, half);
      get_copy_kernel(d, "v_copyfloat16float16", half, half);
      array index(0, uint32), token(0, int32);
      get_copy_kernel(d, "v_copyuint32float32", index, single);
      get_copy_kernel(d, "v_copyint32int64", token, array(0, int64));
      get_copy_kernel(d, "v_copyint32uint32", token, index);
      get_copy_kernel(d, "s_copyuint32uint32", index, index);
      break;
    }
    case 1: {
      for (auto type : {float32, float16}) {
        for (auto op : {"Multiply", "Add", "Divide"}) {
          auto name = std::string("vv_") + op +
              (type == float32 ? "float32" : "float16");
          get_binary_kernel(d, name, type, type, op);
        }
      }
      get_binary_kernel(d, "vv_Subtractfloat32", float32, float32, "Subtract");
      get_binary_kernel(d, "vv_Equalfloat16", float16, bool_, "Equal");
      get_unary_kernel(d, "v_Tanhfloat16float16", float16, float16, "Tanh");
      break;
    }
    case 2: {
      // Affine INT4, FP16 activations and group size 128.
      auto affine =
          [&](bool nax, std::string op, std::string suffix, auto... args) {
            auto fn = "affine_" + op;
            auto name = fn + "_float16_t_gs_128_b_4_hgs_0" + suffix;
            auto spec = get_template_definition(
                name, fn, get_type_string(float16), 128, 4, false, args...);
            (nax ? get_qmm_nax_kernel : get_quantized_kernel)(
                d, name, spec, "affine");
          };
      affine(false, "dequantize", "");
      if (metal::is_nax_available()) {
        for (auto op : {"qmm_t_nax", "qmm_t_nax_splitk"}) {
          affine(
              true,
              op,
              "_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
              true,
              false,
              64,
              64,
              64,
              4,
              1);
        }
        affine(true, "qmv_nax", "_wk_8_bn_32", 8, 32);
      }
      affine(false, "qmv_fast", "_batch_0_pr_0_r_4", false, false, 4);
      break;
    }
    case 3: {
      attention(d, false, false, false);
      // FP32 initialization during model loading.
      get_binary_kernel(d, "vs_Minimumfloat32", float32, float32, "Minimum");
      get_unary_kernel(d, "v_ErfInvfloat32float32", float32, float32, "ErfInv");
      break;
    }
  }
}

// These hints use the same specializations as greedy, single-request decode.
void prepare_decode(metal::Device& d, unsigned lane) {
  array half(0, float16);
  switch (lane) {
    case 0:
      get_gather_front_kernel(d, float16, uint32, false, 2);
      get_gather_front_kernel(d, uint32, uint32, false, 1);
      get_gather_kernel(d, float16, uint32, false, 1, 3);
      break;
    case 1: {
      const bool off = false;
      metal::MTLFCList constants = {
          {&off, MTL::DataTypeBool, 0}, {&off, MTL::DataTypeBool, 1}};
      for (int n : {4, 3}) {
        auto name = fmt::format("gemv_wide_float16_nv{}_kl32", n);
        get_gemv_wide_kernel(
            d, name, name + "_nc0_axpby0", constants, half, n, 32);
      }
      break;
    }
    case 2:
      for (int n : {3, 2}) {
        auto name = fmt::format(
            "affine_qmv_wide_float16_t_gs_128_b_4_hgs_0_nv_{}_kl_8_batch_0", n);
        auto spec = get_template_definition(
            name,
            "affine_qmv_wide",
            get_type_string(float16),
            128,
            4,
            false,
            n,
            8,
            false);
        get_quantized_kernel(d, name, spec, "affine");
      }
      get_gather_axis_kernel(d, float16, uint32, false, true, false);
      break;
    case 3:
      get_sort_kernel(
          d,
          "carg_block_sort_float16_uint32_bn512_tn4",
          half,
          array(0, uint32),
          512,
          4);
      get_reduce_kernel(
          d,
          "row_reduce_looped_1_reduce_sumfloat16",
          "row_reduce_looped",
          "sum",
          float16,
          float16,
          "int",
          1);
      get_gather_axis_kernel(d, uint32, uint32, false, true, true);
      break;
  }
}

using Arrays = std::vector<array>;

// Trace small, lazy FP16 graphs. No eval, user data or saved shader source.
template <bool residual>
Arrays centered_norm(const Arrays& args) {
  constexpr size_t i = residual ? 1 : 0;
  auto x = astype(args[i], float32);
  auto variance = mean(x * x, -1, true);
  auto y = x * rsqrt(variance + args[i + 2]);
  auto scaled =
      astype(y * (array(1.f) + astype(args[i + 1], float32)), float16);
  return {residual ? args[0] + scaled : scaled};
}

bool prepare_fused(metal::Device& d, unsigned lane) {
  auto x = zeros({1, 4, 128}, float16);
  auto other = zeros({1, 4, 128}, float16);
  auto weight = zeros({128}, float16);
  array eps(1e-6f);
  int compiled = 0;
  auto warm = [&](const array& output, bool strided) {
    if (!output.has_primitive()) {
      return;
    }
    auto* op = dynamic_cast<const Compiled*>(&output.primitive());
    if (!op) {
      return; // Fusion disabled or graph changed.
    }
    auto name = op->lib_name();
    auto lib =
        d.get_library(name, [&]() { return compiled_metal_source(*op); });
    if (strided) {
      d.get_kernel(name + "_strided_2", lib);
      d.get_kernel(name + "_strided_1", lib);
    } else {
      d.get_kernel(name + "_contiguous", lib);
    }
    ++compiled;
  };
  switch (lane) {
    case 0: {
      auto norm = compile(centered_norm<false>, true)({x, weight, eps});
      // The sum reduction separates the square from the final scaling.
      for (const auto& input : norm.front().inputs()) {
        if (input.has_primitive() &&
            dynamic_cast<const Reduce*>(&input.primitive())) {
          warm(input.inputs().front(), false);
        }
      }
      warm(norm.front(), true);
      break;
    }
    case 1: {
      auto gate = compile(
          [](const Arrays& a) -> Arrays { return {a[0] * sigmoid(a[1])}; },
          true);
      warm(gate({x, other}).front(), false);
      break;
    }
    case 2: {
      auto silu = compile(
          [](const Arrays& a) -> Arrays {
            return {a[0] * sigmoid(a[0]) * a[1]};
          },
          true);
      warm(silu({x, other}).front(), false);
      break;
    }
    case 3: {
      auto norm = compile(centered_norm<true>, true)({other, x, weight, eps});
      warm(norm.front(), true);
      break;
    }
  }
  return compiled == (lane == 0 ? 2 : 1);
}

// These kernels run during the first projection checks and prefill.
// The gather indices here are signed, unlike those in greedy decode.
void prepare_prefill_checks(metal::Device& d, unsigned lane) {
  switch (lane) {
    case 0:
      // Glimmer combines the single-tile and block parity checks.
      get_binary_kernel(d, "ss_LogicalAndbool_", bool_, bool_, "LogicalAnd");
      get_reduce_kernel(
          d, "all_reduce_andbool_", "all_reduce", "and", bool_, bool_, "int64_t");
      break;
    case 1:
      get_reduce_kernel(
          d,
          "row_reduce_looped_1_reduce_sumfloat32",
          "row_reduce_looped",
          "sum",
          float32,
          float32,
          "int",
          1);
      break;
    case 2:
      get_reduce_kernel(
          d, "row_reduce_simple_sumfloat32", "row_reduce_simple", "sum",
          float32, float32, "size_t");
      get_steel_gemm_splitk_accum_kernel(
          d, "steel_gemm_splitk_accum_float16_float32",
          array(0, float32), array(0, float16), false);
      break;
    case 3:
      get_gather_front_kernel(d, float16, int32, false, 2);
      get_gather_front_kernel(d, uint32, int32, false, 1);
      break;
  }
}

void prepare_window(metal::Device& d, unsigned lane) {
  switch (lane) {
    case 0:
      get_arange_kernel(d, "arangeint32", array(0, int32));
      get_binary_kernel(d, "vs_Addint32", int32, int32, "Add");
      break;
    case 1:
      get_binary_kernel(d, "g2_Lessint32", int32, bool_, "Less");
      get_binary_kernel(
          d, "g2_GreaterEqualint32", int32, bool_, "GreaterEqual");
      break;
    case 2:
      get_binary_kernel(d, "vvn_BitwiseAndbool_", bool_, bool_, "BitwiseAnd");
      break;
    case 3:
      attention(d, true, true, false);
      attention(d, true, false, false);
      attention(d, false, true, true);
      break;
  }
}
} // namespace

// Mirror CustomKernel::eval_gpu using the source of an unevaluated output.
// Neither the input arrays nor any live inference device state are touched.
bool mlx_swift_prepare_custom_kernel(mlx_array output) {
  using namespace mlx::core;
  try {
    if (!output.ctx || !config::get("MLX_METAL_RUNTIME_COMPILE", 1) ||
        !metal::is_available()) {
      return false;
    }
    const auto& a = mlx_array_get_(output);
    if (!a.has_primitive()) {
      return false;
    }
    auto* op = dynamic_cast<const fast::CustomKernel*>(&a.primitive());
    if (!op) {
      return false;
    }
    const auto [name, source, hash, grid, threadgroup, shapes, contiguous,
                init, scalars, precompiled, shared, options, structs] = op->state();
    if (precompiled || source.empty()) {
      return false;
    }
    auto pool = metal::new_scoped_memory_pool();
    metal::Device scratch;
    auto lib = scratch.get_library(
        fmt::format("{}_{:x}_{}", name, hash, options),
        options,
        [&text = source]() { return metal::utils() + text; });
    scratch.get_kernel(name, lib);
    return true;
  } catch (...) {
    return false;
  }
}

bool mlx_swift_prepare_inference(unsigned group) {
  return mlx_swift_prepare_inference_hint(0, group);
}

bool mlx_swift_prepare_inference_hint(unsigned hint, unsigned lane) {
  try {
    namespace backend = mlx::core::metal;
    if (lane >= 4 || hint > 4 ||
        !mlx::core::config::get("MLX_METAL_RUNTIME_COMPILE", 1) ||
        !backend::is_available()) {
      return false;
    }
    auto pool = backend::new_scoped_memory_pool();
    backend::Device scratch;
    switch (hint) {
      case 0:
        prepare(scratch, lane);
        break;
      case 1:
        return prepare_fused(scratch, lane);
      case 2:
        prepare_window(scratch, lane);
        break;
      case 3:
        prepare_decode(scratch, lane);
        break;
      case 4:
        prepare_prefill_checks(scratch, lane);
        break;
    }
    return true;
  } catch (...) {
    // A hint can become obsolete as the JIT changes. Demand compilation
    // independently selects and validates the actual kernels.
    return false;
  }
}
#endif
