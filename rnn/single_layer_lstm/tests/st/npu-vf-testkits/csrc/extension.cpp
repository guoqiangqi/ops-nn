/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file extension.cpp
 * \brief
 */

#include <Python.h>

extern "C"
{
    /* Creates a dummy empty _C module that can be imported from Python.
       The import from Python will load the .so consisting of this file
       in this extension, so that the TORCH_LIBRARY static initializers
       below are run. */
    PyObject *PyInit__C(void)
    {
        static struct PyModuleDef module_def = {
            PyModuleDef_HEAD_INIT,
            "_C", /* name of module */
            NULL, /* module documentation, may be NULL */
            -1,   /* size of per-interpreter state of the module,
                     or -1 if the module keeps state in global variables. */
            NULL, /* methods */
        };
        PyObject* module = PyModule_Create(&module_def);
        if (module == nullptr) return nullptr;
#ifdef NPU_VF_FORWARD_ACLNN
        const char* backend = "aclnn";
#elif defined(NPU_VF_FORWARD_L0)
        const char* backend = "l0op";
#else
        const char* backend = "raw_diagnostic";
#endif
        if (PyModule_AddStringConstant(module, "forward_backend", backend) < 0) {
            Py_DECREF(module);
            return nullptr;
        }
        return module;
    }
}
