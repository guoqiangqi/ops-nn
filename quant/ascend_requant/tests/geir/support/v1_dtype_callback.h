/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_REQUANT_GEIR_V1_DTYPE_CALLBACK_H
#define ASCEND_REQUANT_GEIR_V1_DTYPE_CALLBACK_H

#include <climits>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <vector>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "register/op_impl_kernel_registry.h"
#include "support/geir_common.h"

namespace geir_test {

inline bool PathWithin(const char *path, const char *directory)
{
    char resolved_path[PATH_MAX] = {};
    char resolved_directory[PATH_MAX] = {};
    if (path == nullptr || directory == nullptr ||
        realpath(path, resolved_path) == nullptr ||
        realpath(directory, resolved_directory) == nullptr) {
        return false;
    }
    const std::string child(resolved_path);
    const std::string parent(resolved_directory);
    return child == parent ||
        (child.size() > parent.size() &&
         child.compare(0U, parent.size(), parent) == 0 &&
         child[parent.size()] == '/');
}

class V1DTypeCallback {
public:
    bool Load(const std::string &op_type)
    {
        const char *so = std::getenv("GEIR_OPMASTER_SO");
        const char *vendor = std::getenv("GEIR_VENDOR_DIR");
        if (so == nullptr || vendor == nullptr) {
            std::fprintf(stderr,
                         "GEIR_OPMASTER_SO/GEIR_VENDOR_DIR is not set\n");
            return false;
        }
        registry_ = std::make_shared<gert::OpImplSpaceRegistryV2>();
        const gert::OppSoDesc descriptor(
            {ge::AscendString(so)}, ge::AscendString("geir-st-dtype"));
        if (registry_->AddSoToRegistry(descriptor) != ge::GRAPH_SUCCESS) {
            std::fprintf(stderr, "AddSoToRegistry failed: %s\n", so);
            return false;
        }
        implementation_ = registry_->GetOpImpl(op_type.c_str());
        if (implementation_ == nullptr ||
            implementation_->infer_datatype == nullptr) {
            std::fprintf(stderr, "no InferDataType for %s\n",
                         op_type.c_str());
            implementation_ = nullptr;
            return false;
        }
        Dl_info info = {};
        if (dladdr(reinterpret_cast<const void *>(
                       implementation_->infer_datatype), &info) == 0 ||
            !PathWithin(info.dli_fname, vendor)) {
            std::fprintf(stderr,
                         "InferDataType callback is not from staging\n");
            implementation_ = nullptr;
            return false;
        }
        char resolved_path[PATH_MAX] = {};
        if (realpath(info.dli_fname, resolved_path) == nullptr) {
            std::fprintf(stderr,
                         "cannot resolve InferDataType callback path\n");
            implementation_ = nullptr;
            return false;
        }
        op_type_ = op_type;
        std::printf(
            "CALLBACK-SOURCE op=%s kind=InferDataType path=%s value=PASS\n",
            op_type_.c_str(), resolved_path);
        return true;
    }

    bool Run(const std::string &case_id,
             const std::vector<DType> &inputs,
             const std::vector<DType> &expected_outputs,
             bool expect_reject) const
    {
        std::string input_text;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (i != 0U) {
                input_text += ",";
            }
            input_text += GeTypeName(ToGeType(inputs[i]));
        }

        std::string expected;
        std::string undefined_outputs;
        for (size_t i = 0; i < expected_outputs.size(); ++i) {
            if (i != 0U) {
                expected += ",";
                undefined_outputs += ",";
            }
            expected += expect_reject
                ? "REJECT" : GeTypeName(ToGeType(expected_outputs[i]));
            undefined_outputs += "DT_UNDEFINED";
        }
        if (implementation_ == nullptr) {
            std::printf(
                "DTYPE-INFER case=%s inputs=%s before=DT_UNDEFINED "
                "actual=%s expected=%s status=-1 value=FAIL\n",
                case_id.c_str(), input_text.c_str(),
                undefined_outputs.c_str(), expected.c_str());
            return false;
        }
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType(op_type_.c_str())
            .OpName(case_id.c_str())
            .IONum(inputs.size(), expected_outputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            builder.InputTensorDesc(i, ToGeType(inputs[i]),
                                    ge::FORMAT_ND, ge::FORMAT_ND);
        }
        for (size_t i = 0; i < expected_outputs.size(); ++i) {
            builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = builder.Build();
        auto *context = holder.GetContext();
        if (context == nullptr) {
            std::printf(
                "DTYPE-INFER case=%s inputs=%s before=DT_UNDEFINED "
                "actual=%s expected=%s status=-2 value=FAIL\n",
                case_id.c_str(), input_text.c_str(),
                undefined_outputs.c_str(), expected.c_str());
            return false;
        }
        for (size_t i = 0; i < expected_outputs.size(); ++i) {
            context->SetOutputDataType(i, ge::DT_UNDEFINED);
        }
        const uint32_t status =
            implementation_->infer_datatype(context);
        bool pass = expect_reject ? status != 0U : status == 0U;
        std::string actual;
        for (size_t i = 0; i < expected_outputs.size(); ++i) {
            if (i != 0U) {
                actual += ",";
            }
            const ge::DataType output = context->GetOutputDataType(i);
            actual += GeTypeName(output);
            pass = pass &&
                (expect_reject
                    ? output == ge::DT_UNDEFINED
                    : output == ToGeType(expected_outputs[i]));
        }
        std::printf(
            "DTYPE-INFER case=%s inputs=%s before=DT_UNDEFINED "
            "actual=%s expected=%s status=%u value=%s\n",
            case_id.c_str(), input_text.c_str(), actual.c_str(),
            expected.c_str(), status, pass ? "PASS" : "FAIL");
        return pass;
    }

private:
    std::string op_type_;
    std::shared_ptr<gert::OpImplSpaceRegistryV2> registry_;
    const gert::OpImplKernelRegistry::OpImplFunctionsV2 *implementation_ =
        nullptr;
};

}  // namespace geir_test

#endif
