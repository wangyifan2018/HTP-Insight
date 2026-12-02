#include "HTP/core/qhpi.h"

#include <cstddef>

#if defined(__hexagon__) && defined(__HVX__) && !defined(INSIGHT_RELU_SCALAR)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

namespace {

void relu_u8(const uint8_t *input, uint8_t *output, std::size_t count, uint8_t zero) {
  std::size_t index = 0;
#if defined(__hexagon__) && defined(__HVX__) && !defined(INSIGHT_RELU_SCALAR)
  constexpr auto width = sizeof(HVX_Vector);
  const auto threshold = Q6_V_vsplat_R(static_cast<uint32_t>(zero) * 0x01010101u);
  for (; count - index >= width; index += width) {
    // Fixed-size copies let Clang emit unaligned HVX loads/stores without
    // requiring alignment that QHPI's flat tensor signature does not promise.
    HVX_Vector values;
    __builtin_memcpy(&values, input + index, width);
    const auto clamped = Q6_Vub_vmax_VubVub(values, threshold);
    __builtin_memcpy(output + index, &clamped, width);
  }
#endif
  for (; index < count; ++index) {
    output[index] = input[index] < zero ? zero : input[index];
  }
}

uint32_t execute(QHPI_RuntimeHandle *, uint32_t num_outputs, QHPI_Tensor **outputs,
                 uint32_t num_inputs, const QHPI_Tensor *const *inputs) {
  if (num_inputs != 1 || num_outputs != 1) return QHPI_ERROR_FATAL;
  const auto input_quant = qhpi_tensor_quant_parameters(inputs[0]);
  const auto output_quant = qhpi_tensor_quant_parameters(outputs[0]);
  if (input_quant.zero_offset != output_quant.zero_offset ||
      input_quant.stepsize != output_quant.stepsize ||
      input_quant.zero_offset < 0 || input_quant.zero_offset > 255) {
    return QHPI_UNSUPPORTED;
  }

  const auto shape = qhpi_tensor_padded_shape(inputs[0]);
  const auto output_shape = qhpi_tensor_padded_shape(outputs[0]);
  if (shape.rank != 4 || shape.rank != output_shape.rank) return QHPI_UNSUPPORTED;
  std::size_t count = 1;
  for (uint32_t axis = 0; axis < shape.rank; ++axis) {
    if (shape.dims[axis] != output_shape.dims[axis]) return QHPI_UNSUPPORTED;
    count *= shape.dims[axis];
  }
  const auto *input = static_cast<const uint8_t *>(qhpi_tensor_raw_data(inputs[0]));
  auto *output = static_cast<uint8_t *>(qhpi_tensor_raw_data(outputs[0]));
  const auto zero = static_cast<uint8_t>(input_quant.zero_offset);
  relu_u8(input, output, count, zero);
  return QHPI_SUCCESS;
}

QHPI_Tensor_Signature_v1 signature{
    QHPI_QUINT8, QHPI_LAYOUT_FLAT_4, QHPI_STORAGE_DIRECT, QHPI_MEM_LOC_DDR_OR_TCM,
};

QHPI_Kernel_v1 kernel{
    .function_name = "InsightReluU8",
    .function = execute,
    .resources = QHPI_RESOURCE_HVX,
    .min_inputs = 1,
    .input_signature = &signature,
    .min_outputs = 1,
    .output_signature = &signature,
};

QHPI_OpInfo_v1 op{
    .name = "InsightReluPackage::InsightRelu",
    .num_kernels = 1,
    .kernels = &kernel,
};

}  // namespace

extern "C" void register_insightrelu_ops() {
  qhpi_register_ops_v1(1, &op, "InsightReluPackage");
}
