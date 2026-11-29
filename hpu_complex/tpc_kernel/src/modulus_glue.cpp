#include <cstring>
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

namespace api = tpc_lib_api;
constexpr char guid[] = "complex_modulus_f32_gaudi2";

extern "C" {
extern const char _binary___complex_modulus_f32_gaudi2_o_start[];
extern const char _binary___complex_modulus_f32_gaudi2_o_end[];

api::GlueCodeReturn GetKernelGuids(api::DeviceId device, uint32_t* count, api::GuidInfo* guids)
{
    const bool supported = device == api::DEVICE_ID_GAUDI2;
    if (count != nullptr) *count = supported ? 1 : 0;
    if (guids != nullptr && supported) std::strcpy(guids[0].name, guid);
    return api::GLUE_SUCCESS;
}

api::GlueCodeReturn InstantiateTpcKernel(api::HabanaKernelParams* in,
                                        api::HabanaKernelInstantiation* out)
{
    if (std::strcmp(in->guid.name, guid) != 0) return api::GLUE_NODE_NOT_FOUND;
    if (in->inputTensorNr != 1) {
        in->inputTensorNr = 1;
        return api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in->outputTensorNr != 1) {
        in->outputTensorNr = 1;
        return api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    const auto& pairs = in->inputTensors[0].geometry;
    const auto& result = in->outputTensors[0].geometry;
    if (pairs.dataType != api::DATA_F32 || result.dataType != api::DATA_F32) {
        return api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (pairs.dims != 1 || pairs.maxSizes[0] % 2 != 0) return api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (result.dims != 1 || result.maxSizes[0] != pairs.maxSizes[0] / 2) {
        return api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    auto& input = out->inputTensorAccessPattern[0].mapping[0];
    input.indexSpaceDim = 0;
    input.a = 128;
    input.start_b = 0;
    input.end_b = 127;
    auto& output = out->outputTensorAccessPattern[0].mapping[0];
    output.indexSpaceDim = 0;
    output.a = 64;
    output.start_b = 0;
    output.end_b = 63;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = (result.maxSizes[0] + 63) / 64;

    const auto bytes = static_cast<unsigned>(_binary___complex_modulus_f32_gaudi2_o_end -
                                             _binary___complex_modulus_f32_gaudi2_o_start);
    if (out->kernel.elfSize < bytes) {
        out->kernel.elfSize = bytes;
        return api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    out->kernel.elfSize = bytes;
    std::memcpy(out->kernel.kernelElf, _binary___complex_modulus_f32_gaudi2_o_start, bytes);
    return api::GLUE_SUCCESS;
}

api::GlueCodeReturn GetShapeInference(api::DeviceId, const api::ShapeInferenceParams*,
                                      api::ShapeInferenceOutput*)
{
    return api::GLUE_SUCCESS;
}
}
