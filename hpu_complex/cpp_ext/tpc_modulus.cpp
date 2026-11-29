#include <torch/extension.h>
#include <limits>
#ifdef HPU_COMPLEX_LAZY
#include <c10/core/Event.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include "hpu_custom_op.h"
#else
#include "hpu_custom_op_pt2.h"
#endif

namespace {
constexpr char op_name[] = "hpu_complex::packed_modulus";
constexpr char guid[] = "complex_modulus_f32_gaudi2";

auto output_shape(const at::Stack& inputs) -> std::vector<int64_t> {
    return {inputs[0].toTensor().size(0) / 2};
}

const bool registered = [] {
    using namespace habana::custom_op;
#ifdef HPU_COMPLEX_LAZY
    std::vector<InputDesc> inputs{{input_type::TENSOR, 0}};
    std::vector<OutputDesc> outputs{{0, c10::ScalarType::Float, output_shape}};
    REGISTER_CUSTOM_OP_ATTRIBUTES(op_name, guid, inputs, outputs, nullptr);
#else
    auto meta = [](const at::Stack& inputs) -> habana::PartialOutputMetaDataVector {
        return {habana::PartialOutputMetaData{c10::ScalarType::Float, output_shape(inputs)}};
    };
    registerUserCustomOp(op_name, guid, meta, nullptr);
#endif
    return true;
}();

at::Tensor packed_modulus(const at::Tensor& data) {
    TORCH_CHECK(data.dim() == 1 && data.numel() % 2 == 0 && data.is_contiguous()
                && data.scalar_type() == at::kFloat, "expected contiguous float32 real/imaginary pairs");
    TORCH_CHECK(data.numel() <= std::numeric_limits<int>::max(), "packed input exceeds Gaudi2 tensor coordinates");
    if (data.numel() == 0) return data.new_empty({0});
    std::vector<c10::IValue> inputs{data};
#ifdef HPU_COMPLEX_LAZY
    // Gaudi's lazy custom-op descriptor reads its inputs from the current graph.
    // Recording on their stream submits any pending layout materialization.
    c10::impl::VirtualGuardImpl guard(data.device().type());
    c10::Event ready(data.device().type());
    ready.record(guard.getStream(data.device()));
    auto op = habana::custom_op::HabanaCustomOpDescriptor::getCustomOpDescriptor(op_name);
#else
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(op_name);
#endif
    return op.execute(inputs)[0];
}
}

TORCH_LIBRARY_FRAGMENT(hpu_complex, m) {
    m.def("packed_modulus(Tensor data) -> Tensor");
}
TORCH_LIBRARY_IMPL(hpu_complex, HPU, m) {
    m.impl("packed_modulus", packed_modulus);
}
TORCH_LIBRARY_IMPL(hpu_complex, Meta, m) {
    m.impl("packed_modulus", [](const at::Tensor& data) { return data.new_empty({data.size(0) / 2}); });
}
