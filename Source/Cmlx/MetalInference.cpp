// Copyright © 2026 PicoMLX. All rights reserved.

#if defined(__APPLE__)
#include "include/metal_warmup.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/config.h"

namespace {
using namespace mlx::core;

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
          auto name = std::string("vv_") + op + (type == float32 ? "float32" : "float16");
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
      auto affine = [&](bool nax, std::string op, std::string suffix, auto... args) {
        auto fn = "affine_" + op;
        auto name = fn + "_float16_t_gs_128_b_4_hgs_0" + suffix;
        auto spec = get_template_definition(
            name, fn, get_type_string(float16), 128, 4, false, args...);
        (nax ? get_qmm_nax_kernel : get_quantized_kernel)(d, name, spec, "affine");
      };
      affine(false, "dequantize", "");
      if (metal::is_nax_available()) {
        for (auto op : {"qmm_t_nax", "qmm_t_nax_splitk"}) {
          affine(true, op, "_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
                 true, false, 64, 64, 64, 4, 1);
        }
        affine(true, "qmv_nax", "_wk_8_bn_32", 8, 32);
      }
      affine(false, "qmv_fast", "_batch_0_pr_0_r_4", false, false, 4);
      break;
    }
    case 3: {
      // Causal prefill with 128-wide heads, no explicit mask or window.
      const bool off = false, on = true;
      const int window = 0;
      metal::MTLFCList constants = {
          {&off, MTL::DataTypeBool, 200}, {&off, MTL::DataTypeBool, 201},
          {&off, MTL::DataTypeBool, 300}, {&on, MTL::DataTypeBool, 301},
          {&off, MTL::DataTypeBool, 302}, {&off, MTL::DataTypeBool, 303},
          {&window, MTL::DataTypeInt, 304}};
      array half(0, float16);
      // Match the two dispatches in scaled_dot_product_attention.cpp.
      // The 64x32 tile is only valid with the NAX template.
      const bool nax = metal::is_nax_available();
      const std::string name = nax
          ? "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat16"
          : "steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat16";
      auto hash = name + "_align_Q_n_align_K_n_has_mask_n_do_causal_t"
                         "_has_sinks_n_save_lse_n_window_n";
      if (nax) {
        get_steel_attention_nax_kernel(
            d, name, hash, constants, half, 64, 32, 128, 128, 4, 1, half, false);
      } else {
        get_steel_attention_kernel(
            d, name, hash, constants, half, 32, 16, 128, 128, 4, 1, half);
      }
      // FP32 initialization during model loading.
      get_binary_kernel(d, "vs_Minimumfloat32", float32, float32, "Minimum");
      get_unary_kernel(d, "v_ErfInvfloat32float32", float32, float32, "ErfInv");
      break;
    }
  }
}
} // namespace

bool mlx_swift_prepare_inference(unsigned group) {
  try {
    namespace backend = mlx::core::metal;
    if (group >= 4 || !mlx::core::config::get("MLX_METAL_RUNTIME_COMPILE", 1) ||
        !backend::is_available()) {
      return false;
    }
    auto pool = backend::new_scoped_memory_pool();
    backend::Device scratch;
    prepare(scratch, group);
    return true;
  } catch (...) {
    // A hint can become obsolete as the JIT changes. Demand compilation
    // independently selects and validates the actual kernels.
    return false;
  }
}
#endif
