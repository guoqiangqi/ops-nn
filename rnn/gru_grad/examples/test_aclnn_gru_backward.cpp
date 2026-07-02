/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_gru_backward.cpp
 * \brief GRU Backward 端到端测试 — 验证 host -> tiling -> kernel 流程打通
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>

#include "acl/acl.h"
#include "aclnnop/aclnn_gru_backward.h"

#define CHECK_ACL(msg, expr)                                              \
    do {                                                                   \
        aclError _ret = (expr);                                            \
        if (_ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ERROR] " << msg << " ret=" << _ret              \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

#define CHECK_RET(msg, expr)                                              \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::cerr << "[ERROR] " << msg                                 \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

// 维度 (与 gru.py: B,T,I,H = 2,3,4,5 对齐)
<<<<<<< HEAD
static constexpr int64_t T = 3;
=======
static constexpr int64_t T = 1;
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
static constexpr int64_t B = 2;
static constexpr int64_t I = 4;
static constexpr int64_t H = 5;
static constexpr int64_t GATES = 3;

static int64_t ShapeSize(const std::vector<int64_t> &s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static int CreateTensor(const std::vector<float> &data,
                        const std::vector<int64_t> &shape,
                        aclDataType dtype, void **addr, aclTensor **tensor) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    auto ret = aclrtMalloc(addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return -1;
    ret = aclrtMemcpy(*addr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { aclrtFree(*addr); return -1; }

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];

    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                               strides.data(), 0, ACL_FORMAT_ND,
                               shape.data(), shape.size(), *addr);
    return (*tensor != nullptr) ? 0 : -1;
}

static int CreateZeros(const std::vector<int64_t> &shape,
                       aclDataType dtype, void **addr, aclTensor **tensor) {
    return CreateTensor(std::vector<float>(ShapeSize(shape), 0.0f), shape, dtype, addr, tensor);
}

// Data from PyTorch torch.manual_seed(42), nn.GRU(4,5,1)
// Weights transposed to kernel layout: w_ih[I,3H], w_hh[H,3H]
static std::vector<float> MakeData(const float *src, int64_t n) {
    return std::vector<float>(src, src + n);
}

static void PrintResult(const char *name, void *addr, const std::vector<int64_t> &shape) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host(n);
    aclrtMemcpy(host.data(), bytes, addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << name << "=[";
    for (int64_t i = 0; i < std::min(n, (int64_t)8); ++i)
        std::cout << host[i] << (i + 1 < std::min(n, (int64_t)8) ? "," : "");
    if (n > 8) std::cout << ",...";
    std::cout << "](" << n << " elems)" << std::endl;
}

// 单元素 TensorList
struct TL { void *addr; aclTensor *t; aclTensorList *l; };

static int MakeTL(const std::vector<float> &data, const std::vector<int64_t> &shape,
                  aclDataType dtype, TL &out) {
    if (CreateTensor(data, shape, dtype, &out.addr, &out.t) != 0) return -1;
    aclTensor *a[] = {out.t};
    out.l = aclCreateTensorList(a, 1);
    return (out.l != nullptr) ? 0 : -1;
}

int main() {
    std::cout << "===== GRU Backward ACLNN Test =====" << std::endl;

    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS && ret != ACL_ERROR_REPEAT_INITIALIZE) {
        std::cerr << "aclInit failed " << ret << std::endl;
        return -1;
    }
    int32_t dev = 3;
    CHECK_ACL("aclrtSetDevice", aclrtSetDevice(dev));

    aclrtStream stream = nullptr;
    CHECK_ACL("aclrtCreateStream", aclrtCreateStream(&stream));

    aclDataType dt = ACL_FLOAT;

<<<<<<< HEAD
    // ===== Data from PyTorch torch.manual_seed(42), nn.GRU(4,5,1), T=3 =====
    // Weights: PyTorch [3H,I]/[3H,H] → kernel [I,3H]/[H,3H] (transposed)
    float xData[] = {1.92691505f,1.48728418f,0.90071720f,-2.10552144f,0.67841846f,-1.23454499f,-0.04306748f,-1.60466695f,0.35585979f,-0.68662298f,-0.49335635f,0.24148780f,-1.11090410f,0.09154566f,-2.31692266f,-0.21680473f,-0.30972692f,-0.39571050f,0.80340934f,-0.62159538f,-0.59200031f,-0.06307438f,-0.82855427f,0.33089843f};
    float h0Data[] = {1.35254776f,0.68632191f,-0.32775864f,0.79496872f,0.28151956f,0.05616354f,0.52271605f,-0.23835687f,-0.04990335f,0.52633697f};
    float wIhData[] = {0.36724877f,0.17541084f,1.38516057f,-0.44585201f,1.44513369f,0.85641259f,2.21807575f,0.52316558f,1.17536771f,0.56117386f,-0.45274809f,-0.77177787f,-0.17219082f,0.52378845f,0.05662182f,0.42629617f,0.19707036f,-1.14413595f,0.33832297f,1.69917035f,0.01086814f,-0.33874261f,-1.34067988f,-0.58537054f,-0.56444001f,1.05630016f,-1.46915007f,1.43315518f,0.74395198f,-0.48158428f,-1.04946578f,0.60389882f,0.40481448f,-1.35434330f,-0.49764624f,0.47466138f,-2.50954437f,0.48800105f,0.78458685f,0.02864721f,1.74225271f,-1.35267341f,0.21906050f,0.55263489f,1.03109157f,-0.70476502f,1.01314831f,-0.33081785f,0.51769304f,0.38777846f,-0.57967722f,-0.16911525f,-0.57331902f,0.50686395f,-0.47520983f,-0.49202651f,0.27037355f,-0.56282425f,0.67934042f,0.44053012f};
    float wHhData[] = {-0.36090985f,-0.06059038f,0.07325409f,0.81865299f,1.48047388f,0.34492949f,-1.42412686f,-0.11632604f,0.21755333f,-0.04665506f,-1.43352115f,-0.56652677f,-0.42528340f,0.26251873f,-1.43912387f,0.52138168f,1.04140103f,-0.39973062f,-2.29333448f,0.49756259f,-0.42572311f,-1.33714700f,-0.19333632f,0.65264356f,-0.30627841f,-0.33015841f,-0.98080295f,0.19473360f,-1.65352094f,0.68141943f,1.46111941f,-0.30975288f,0.96333879f,-0.30953038f,0.57120252f,1.11791027f,-1.29557157f,0.05027597f,-0.58548135f,-0.38999635f,0.98120892f,-0.64011902f,-0.49083930f,0.20801467f,-1.15858305f,-0.96366233f,-0.37499669f,0.80325288f,0.71653610f,1.53346729f,-1.45097864f,-0.78613508f,-0.95631564f,-1.24760211f,-0.74994177f,-0.59219033f,-1.53261781f,-0.72513127f,0.46640369f,-0.59225148f,0.15431598f,0.44076687f,-0.14829218f,-2.31844306f,1.30320692f,0.48786801f,1.13399184f,1.50804555f,0.30942851f,-0.50030923f,1.03500319f,1.68964756f,0.02127399f,-0.82927084f,-1.08085895f};
    float rData[] = {0.63377857f,0.40182203f,0.89420253f,0.04252771f,0.99958616f,0.71753889f,0.28688261f,0.90995109f,0.02129847f,0.28871435f,0.29265559f,0.22680670f,0.90736830f,0.97404623f,0.92294651f,0.92074162f,0.29336157f,0.03851970f,0.76512080f,0.44885448f,0.10322197f,0.37939078f,0.68629146f,0.56534344f,0.18620458f,0.84113204f,0.62144172f,0.09570221f,0.53477412f,0.02577941f};
    float zData[] = {0.89151055f,0.29753426f,0.50465173f,0.74327791f,0.59524906f,0.79198062f,0.92189658f,0.97419173f,0.80074579f,0.82392824f,0.41839409f,0.42941183f,0.39481348f,0.32186171f,0.48487213f,0.12591986f,0.97673404f,0.27361232f,0.08339801f,0.32291797f,0.15610993f,0.02989828f,0.33333889f,0.34263176f,0.54059649f,0.34186453f,0.81871378f,0.32292390f,0.52129287f,0.59816891f};
    float nData[] = {0.92373288f,-0.99999261f,0.98433965f,0.81872702f,-0.98605454f,-0.68263167f,0.79289395f,-0.64805293f,-0.93614912f,-0.11434170f,-0.98609895f,0.75982952f,-0.98803258f,0.86670029f,-0.99008596f,-0.99573570f,0.99934465f,-0.04595577f,-0.99535960f,-0.98278010f,0.85065013f,-0.85822284f,-0.21842293f,-0.18278119f,0.71446949f,-0.52093023f,0.97053522f,-0.23703866f,-0.83726192f,-0.56294543f};
    float hnData[] = {-2.66649961f,-1.97231114f,-0.85115701f,-0.71063673f,-1.87417936f,0.08734411f,0.57388395f,0.24228364f,-1.35891068f,0.01217810f,-2.10560083f,-2.07638431f,-1.39640546f,1.79937708f,-2.81651473f,0.27813104f,0.72706228f,0.44259173f,-1.42516255f,0.48648891f,-1.64037263f,-2.24608731f,-0.34105220f,0.44228926f,0.90581667f,0.98360837f,0.54976040f,1.19710290f,-1.16281307f,2.89201522f};
    float hOutData[] = {1.30602586f,-0.49825633f,0.32218698f,0.80106807f,-0.23153225f,-0.09752018f,0.54381788f,-0.24893041f,-0.22649156f,0.41353157f,-0.02708745f,0.21959257f,-0.47074026f,0.84557581f,-0.62228441f,-0.88263255f,0.55441612f,-0.10149214f,-0.93123758f,-0.53188604f,0.71362662f,-0.82599801f,-0.30253011f,0.16956657f,-0.00817499f,-0.64458346f,0.62985277f,-0.19326745f,-0.88625073f,-0.54436666f};
    float dyData[] = {1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f};
=======
    // ===== Data from PyTorch torch.manual_seed(42), nn.GRU(4,5,1) =====
    // Weights: PyTorch [3H,I]/[3H,H] → kernel [I,3H]/[H,3H] (transposed)
    float xData[] = {0.33669037f,0.12880941f,0.23446237f,0.23033303f,-1.12285638f,-0.18632829f,2.20820141f,-0.63799703f};
    float h0Data[] = {0.46165723f,0.26735088f,0.53490466f,0.80935723f,1.11029029f,-1.68979895f,-0.98895991f,0.95797181f,1.32213509f,0.81718975f};
    // w_ih_kernel[I,3H] = w_ih_pytorch[3H,I]^T: reshape to [4,15]
    float wIhData[] = {0.06969858f,0.12015899f,0.18821321f,0.25851610f,0.25816059f,0.22711073f,-0.44270051f,-0.34302303f,0.12881152f,0.14143629f,0.34999305f,0.02815823f,0.13789921f,0.13703352f,0.37091529f,-0.26671728f,0.14903443f,-0.44358048f,-0.30083570f,0.16013639f,-0.23095244f,0.23728175f,0.27142459f,0.25582671f,-0.22568624f,0.09454433f,0.26657036f,-0.32430738f,0.36133221f,-0.12127513f,0.39928219f,-0.19550949f,0.08001824f,-0.27257895f,-0.17278568f,0.36695614f,0.18524192f,-0.00777972f,-0.31775135f,-0.30524126f,-0.15401244f,-0.09317314f,-0.26506436f,0.40224305f,0.43033159f,-0.36907476f,-0.34988371f,0.18113945f,0.37160069f,-0.30487078f,-0.18076573f,-0.10612407f,-0.34747064f,0.13634489f,-0.11402102f,0.30401993f,-0.23875311f,0.04888925f,0.39928219f,-0.19550949f,0.08001824f};
    // w_hh_kernel[H,3H] = w_hh_pytorch[3H,H]^T: reshape to [5,15]
    float wHhData[] = {0.40949646f,-0.15090440f,-0.15854454f,-0.43272147f,-0.25610590f,0.11171559f,-0.05902914f,-0.32462609f,0.01049015f,-0.30548334f,-0.37941453f,-0.24626382f,-0.39140674f,-0.28475791f,0.44703868f,0.08446745f,0.13781321f,-0.41710910f,-0.29371816f,-0.14885765f,0.06993129f,-0.39351279f,-0.19269228f,-0.26773271f,0.00123934f,-0.16640961f,-0.03099001f,-0.30304521f,-0.30696526f,-0.26090521f,-0.15308006f,-0.35297713f,0.37497512f,-0.08875582f,0.38478112f,0.13934374f,-0.37869912f,0.30948755f,-0.12304850f,-0.17142862f,-0.37121880f,-0.44460216f,0.12795256f,-0.09769107f,0.17411059f,-0.36701185f,0.33202440f,-0.32827881f,-0.07722186f,0.09340937f,0.23087482f,0.36104015f,0.40739337f,-0.35460556f,0.11254902f,-0.19235817f,-0.04900781f,-0.33473495f,0.40734836f,-0.32823265f,0.23901387f,0.15716857f,0.14532471f,-0.24178432f,0.40649548f,0.09827537f,0.05752958f,-0.39410913f,0.18773511f,-0.06709125f,-0.20487940f,0.38413256f,0.09970573f,-0.24743274f,-0.22635220f};
    // gates from forward pass (r,z,n,hn,h_out)
    float rData[] = {0.40713379f,0.46593219f,0.43134236f,0.29737332f,0.35005152f,0.21792622f,0.38758352f,0.62972111f,0.07817051f,0.49608532f};
    float zData[] = {0.23197062f,0.69067860f,0.65231925f,0.36161298f,0.42590916f,0.43864173f,0.88467252f,0.84747249f,0.86757797f,0.22874436f};
    float nData[] = {0.36644235f,-0.17950949f,0.15308115f,0.18444158f,-0.04582109f,0.45668671f,0.81822807f,0.15218690f,0.61747748f,-0.80393678f};
    float hnData[] = {0.26551145f,-0.34240264f,0.59324980f,0.05271760f,-0.79631567f,-0.72725153f,0.29648560f,-0.30007419f,-0.28179637f,-0.85646844f};
    float hOutData[] = {0.38852942f,0.12912741f,0.40215197f,0.41041917f,0.44657734f,-0.48485145f,-0.78054148f,0.83506745f,1.22882295f,-0.43311322f};
    // dy = all ones (grad_y = ∂L/∂h_T), dh = all zeros
    float dyData[] = {1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f};
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    float dhData[] = {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    // bias: PyTorch layout [3H] → kernel expects [I,3H]/[H,3H] but not used
    float zero4x15[60] = {0};
    float zero5x15[75] = {0};

    // ---- inputs ----
    void *xAddr; aclTensor *xT;
    CHECK_RET("create x", CreateTensor(MakeData(xData,T*B*I), {T,B,I}, dt, &xAddr, &xT) == 0);

    TL hxTL;
    CHECK_RET("create hx", MakeTL(MakeData(h0Data,B*H), {B,H}, dt, hxTL) == 0);

    void *wIhA, *wHhA, *bIhA, *bHhA;
    aclTensor *wIhT, *wHhT, *bIhT, *bHhT;
    CHECK_RET("w_ih", CreateTensor(MakeData(wIhData,I*GATES*H), {I,GATES*H}, dt, &wIhA, &wIhT) == 0);
    CHECK_RET("w_hh", CreateTensor(MakeData(wHhData,H*GATES*H), {H,GATES*H}, dt, &wHhA, &wHhT) == 0);
    CHECK_RET("b_ih", CreateTensor(MakeData(zero4x15,I*GATES*H), {I,GATES*H}, dt, &bIhA, &bIhT) == 0);
    CHECK_RET("b_hh", CreateTensor(MakeData(zero5x15,H*GATES*H), {H,GATES*H}, dt, &bHhA, &bHhT) == 0);
    aclTensor *pArr[] = {wIhT, wHhT, bIhT, bHhT};
    auto *paramsL = aclCreateTensorList(pArr, 4);
    CHECK_RET("params list", paramsL != nullptr);

    void *dyA; aclTensor *dyT;
    CHECK_RET("dy", CreateTensor(MakeData(dyData,T*B*H), {T,B,H}, dt, &dyA, &dyT) == 0);

    void *dhA; aclTensor *dhT;
    CHECK_RET("dh", CreateTensor(MakeData(dhData,1*B*H), {1,B,H}, dt, &dhA, &dhT) == 0);

    // gates from forward pass
    auto makeGateTL = [&](const float *d) -> TL {
        TL tl;
        if (MakeTL(MakeData(d,T*B*H), {T,B,H}, dt, tl) != 0) { std::cerr << "gateTL failed" << std::endl; }
        return tl;
    };
    TL rTL = makeGateTL(rData), zTL = makeGateTL(zData), nTL = makeGateTL(nData);
    TL hnTL = makeGateTL(hnData), hTL = makeGateTL(hOutData);

    // ---- outputs ----
    void *dxOA; aclTensor *dxOT;
    CHECK_RET("dxOut", CreateZeros({T,B,I}, dt, &dxOA, &dxOT) == 0);

    void *dhPOA; aclTensor *dhPOT;
    CHECK_RET("dhPrevOut", CreateZeros({1,B,H}, dt, &dhPOA, &dhPOT) == 0);

    void *dwIOA, *dwHOA, *dbIOA, *dbHOA;
    aclTensor *dwIOT, *dwHOT, *dbIOT, *dbHOT;
    CHECK_RET("dw_ih_o", CreateZeros({I,GATES*H}, dt, &dwIOA, &dwIOT) == 0);
    CHECK_RET("dw_hh_o", CreateZeros({H,GATES*H}, dt, &dwHOA, &dwHOT) == 0);
    CHECK_RET("db_ih_o", CreateZeros({I,GATES*H}, dt, &dbIOA, &dbIOT) == 0);
    CHECK_RET("db_hh_o", CreateZeros({H,GATES*H}, dt, &dbHOA, &dbHOT) == 0);
    aclTensor *dpArr[] = {dwIOT, dwHOT, dbIOT, dbHOT};
    auto *dpL = aclCreateTensorList(dpArr, 4);
    CHECK_RET("dparamsOut list", dpL != nullptr);

    // ---- call L2 API ----
    std::cout << "[INFO] aclnnGruBackwardGetWorkspaceSize..." << std::endl;
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;

    auto status = aclnnGruBackwardGetWorkspaceSize(
        xT, hxTL.l, paramsL, dyT, dhT,
        rTL.l, zTL.l, nTL.l, hnTL.l, hTL.l,
        nullptr,  // batchSizes
        true,     // hasBias
        1,        // numLayers
        false,    // bidirectional
        false,    // batchFirst
        dxOT, dhPOT, dpL,
        &ws, &exec);

    if (status != 0) {
        std::cerr << "[ERROR] GetWorkspaceSize failed, status=" << status << std::endl;
        return -1;
    }
    std::cout << "[INFO] GetWorkspaceSize OK, ws=" << ws << std::endl;

    void *wsAddr = nullptr;
    if (ws > 0) {
        CHECK_ACL("aclrtMalloc ws", aclrtMalloc(&wsAddr, ws, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    std::cout << "[INFO] aclnnGruBackward..." << std::endl;
    status = aclnnGruBackward(wsAddr, ws, exec, stream);
    if (status != 0) {
        std::cerr << "[ERROR] aclnnGruBackward failed, status=" << status << std::endl;
        return -1;
    }
    CHECK_ACL("aclrtSynchronizeStream", aclrtSynchronizeStream(stream));
    std::cout << "[INFO] aclnnGruBackward OK!" << std::endl;

    // ---- print results ----
    std::cout << "\n===== Results =====" << std::endl;
    PrintResult("dxOut",     dxOA,  {T,B,I});
    PrintResult("dhPrevOut", dhPOA, {1,B,H});
    PrintResult("dwIhOut",   dwIOA, {I,GATES*H});
    PrintResult("dwHhOut",   dwHOA, {H,GATES*H});
    PrintResult("dbIhOut",   dbIOA, {I,GATES*H});
    PrintResult("dbHhOut",   dbHOA, {H,GATES*H});

    // ---- cleanup ----
    if (wsAddr) aclrtFree(wsAddr);
    aclDestroyTensorList(dpL);
    aclrtFree(dxOA); aclDestroyTensor(dxOT);
    aclrtFree(dhPOA); aclDestroyTensor(dhPOT);
    aclrtFree(dwIOA); aclDestroyTensor(dwIOT);
    aclrtFree(dwHOA); aclDestroyTensor(dwHOT);
    aclrtFree(dbIOA); aclDestroyTensor(dbIOT);
    aclrtFree(dbHOA); aclDestroyTensor(dbHOT);

    auto freeTL = [](TL &tl){ aclDestroyTensorList(tl.l); aclrtFree(tl.addr); aclDestroyTensor(tl.t); };
    freeTL(rTL); freeTL(zTL); freeTL(nTL); freeTL(hnTL); freeTL(hTL);
    aclrtFree(dyA); aclDestroyTensor(dyT);
    aclrtFree(dhA); aclDestroyTensor(dhT);
    aclDestroyTensorList(paramsL);
    aclrtFree(wIhA); aclDestroyTensor(wIhT);
    aclrtFree(wHhA); aclDestroyTensor(wHhT);
    aclrtFree(bIhA); aclDestroyTensor(bIhT);
    aclrtFree(bHhA); aclDestroyTensor(bHhT);
    freeTL(hxTL);
    aclrtFree(xAddr); aclDestroyTensor(xT);

    aclrtDestroyStream(stream);
    aclrtResetDevice(dev);
    aclFinalize();
    std::cout << "\n[INFO] TEST PASSED!" << std::endl;
    return 0;
}
