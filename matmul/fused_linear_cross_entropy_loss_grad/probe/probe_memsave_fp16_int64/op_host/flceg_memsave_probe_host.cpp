/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details on using this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* probe_memsave_fp16_int64 — Host 直调入口
 *
 * 流程：读 meta/输入 → MatmulApiTiling×3（运行期平台参数，禁硬编码；降级路径打印告警）
 *   → 组装 plain struct tiling → 3 段 kernel 直调（fwdGemm → vector → bwdGemm，段间 host 流同步）
 *   → D2H 输出写文件
 *
 * 穿刺编排说明：段间同步采用 host 流同步（aclrtSynchronizeStream）而非 kernel 内 AIC↔AIV 跨核
 * 握手——段内 API 用法组合与省显存 prologue 数值链是本穿刺目标；单 kernel 段间编排属主线
 * P-3 POC 范围（DESIGN.md §3.1 待验证项），本穿刺为其提供段级数据依赖与数学正确性证据。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>

#include "acl/acl.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/flceg_memsave_tiling.h"
#include "data_utils.h"

// kernel launch 封装（op_kernel/*.asc 提供）
extern "C" void flceg_fwd_gemm_launch(aclrtStream stream, void* input, void* weight, void* logits,
                                      void* tiling, uint32_t blockDim);
extern "C" void flceg_memsave_vector_launch(aclrtStream stream, void* logits, void* grad, void* lmax,
                                            void* lsum, void* mask, void* idx, void* u, void* tiling,
                                            uint32_t blockDim);
extern "C" void flceg_bwd_gemm_launch(aclrtStream stream, void* u, void* input, void* weight,
                                      void* inputGrad, void* weightGrad, void* tiling, uint32_t blockDim);

namespace {

using FlcegMemsaveTiling = ::FlcegMemsaveTiling;

int64_t AlignUp(int64_t x, int64_t align)
{
    return (x + align - 1) / align * align;
}

// ============================================================================
// GEMM tiling：MatmulApiTiling（CANN 自有库）+ 强制覆写（api-matmul 检查清单）
// 填充 kernel 侧 AscendC::tiling::TCubeTiling（与 optiling::TCubeTiling 字节布局兼容）
// ============================================================================
struct GemmDesc {
    int32_t m;
    int32_t n;
    int32_t k;
    bool transA;
    bool transB;
    matmul_tiling::DataType dtypeC;  // fwd=FP32（logits 精度面）；dgrad/wgrad=FP16（输出契约）
};

bool CalcCubeTiling(const GemmDesc& desc, int32_t forcedSingleCoreM, int32_t forcedSingleCoreN,
                    AscendC::tiling::TCubeTiling& out)
{
    platform_ascendc::PlatformAscendC* platform = platform_ascendc::PlatformAscendCManager::GetInstance(nullptr);
    if (platform == nullptr) {
        // 直调环境运行期平台查询失败时的降级路径（仅穿刺告警；平台参数仍交由 CANN 库内部默认）
        printf("[WARN] PlatformAscendCManager::GetInstance(nullptr) failed, try explicit soc string\n");
        platform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend950");
    }
    if (platform == nullptr) {
        printf("ERROR: platform info unavailable\n");
        return false;
    }
    matmul_tiling::MatmulApiTiling apiTiling(*platform);
    apiTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                       matmul_tiling::DataType::DT_FLOAT16, desc.transA);
    apiTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                       matmul_tiling::DataType::DT_FLOAT16, desc.transB);
    apiTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, desc.dtypeC);
    apiTiling.SetShape(desc.m, desc.n, desc.k);
    apiTiling.SetOrgShape(desc.m, desc.n, desc.k);
    apiTiling.SetBias(false);
    apiTiling.SetMadType(matmul_tiling::MatrixMadType::NORMAL);
    if (apiTiling.GetTiling(out) != 0) {
        printf("ERROR: GetTiling failed (M=%d N=%d K=%d)\n", desc.m, desc.n, desc.k);
        return false;
    }
    // 强制覆写问题维度（api-matmul §8：host GetTiling 后覆写 M/N/Ka/Kb）
    out.M = desc.m;
    out.N = desc.n;
    out.Ka = desc.k;
    out.Kb = desc.k;
    // 穿刺切分约束（正确性优先）：
    //   forcedSingleCoreN > 0 → N 维不切（transB/非转 B 列切片物理布局依赖规避）
    //   forcedSingleCoreM > 0 → M 维不切（transA 的 M 块切分物理列切片规避）
    if (forcedSingleCoreM > 0) {
        out.singleCoreM = forcedSingleCoreM;
    } else {
        // M 块切分允许（非转 A 行连续）：16 对齐钳制保证 M 尾块 16 对齐
        int32_t scm = out.singleCoreM;
        scm = static_cast<int32_t>(AlignUp(scm, 16));
        if (scm > desc.m || scm <= 0) {
            scm = static_cast<int32_t>(AlignUp(desc.m, 16));
        }
        out.singleCoreM = scm;
    }
    if (forcedSingleCoreN > 0) {
        out.singleCoreN = forcedSingleCoreN;
    } else {
        int32_t scn = out.singleCoreN;
        scn = static_cast<int32_t>(AlignUp(scn, 16));
        if (scn > desc.n || scn <= 0) {
            scn = static_cast<int32_t>(AlignUp(desc.n, 16));
        }
        out.singleCoreN = scn;
    }
    out.usedCoreNum = 0;  // kernel 侧不消费（blockDim 由 host 计算）
    return true;
}

void DumpCubeTiling(const char* tag, const AscendC::tiling::TCubeTiling& t)
{
    printf("[tiling:%s] M=%d N=%d Ka=%d Kb=%d scm=%d scn=%d sck=%d baseM=%d baseN=%d baseK=%d "
           "stepM=%d stepN=%d depthA1=%d depthB1=%d dbL0C=%d\n",
           tag, t.M, t.N, t.Ka, t.Kb, t.singleCoreM, t.singleCoreN, t.singleCoreK, t.baseM, t.baseN,
           t.baseK, t.stepM, t.stepN, t.depthA1, t.depthB1, t.dbL0C);
}

struct CaseShapes {
    int64_t bt = 0;
    int64_t v = 0;
    int64_t h = 0;
};

bool ReadMeta(const std::string& dir, CaseShapes& shapes, int64_t& btPad)
{
    FILE* fp = fopen((dir + "/meta.txt").c_str(), "r");
    if (fp == nullptr) {
        printf("ERROR: open %s/meta.txt failed\n", dir.c_str());
        return false;
    }
    long bt = 0, v = 0, h = 0, btp = 0;
    if (fscanf(fp, "%ld %ld %ld %ld", &bt, &v, &h, &btp) != 4) {
        printf("ERROR: parse meta.txt failed\n");
        fclose(fp);
        return false;
    }
    fclose(fp);
    shapes.bt = bt;
    shapes.v = v;
    shapes.h = h;
    btPad = btp;
    if (btPad != AlignUp(shapes.bt, 16)) {
        printf("ERROR: meta btPad=%ld mismatch (bt=%ld)\n", btp, bt);
        return false;
    }
    return true;
}

bool ReadBin(const std::string& path, size_t bytes, std::vector<uint8_t>& buf)
{
    buf.resize(bytes);
    if (!ReadFile(path, bytes, buf.data(), bytes)) {
        printf("ERROR: read %s failed\n", path.c_str());
        return false;
    }
    return true;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
};

bool MallocDev(DevBuf& b, size_t bytes)
{
    b.bytes = bytes;
    return aclrtMalloc(&b.ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
}

double MsSince(const std::chrono::steady_clock::time_point& t0)
{
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

// ============================================================================
// main：<caseDir>（含 input/ meta 与数据；输出写 <caseDir>/output）
// ============================================================================
int main(int argc, char* argv[])
{
    if (argc < 2) {
        printf("Usage: %s <caseDir>\n", argv[0]);
        return -1;
    }
    const std::string caseDir = argv[1];

    CaseShapes shapes;
    int64_t btPad = 0;
    if (!ReadMeta(caseDir, shapes, btPad)) {
        return -1;
    }
    const int64_t bt = shapes.bt;
    const int64_t v = shapes.v;
    const int64_t h = shapes.h;
    printf("=== probe_memsave_fp16_int64: BT=%ld V=%ld H=%ld (btPad=%ld) ===\n", bt, v, h, btPad);

    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        printf("ERROR: aclInit ret=%d\n", (int32_t)ret);
        return ret;
    }
    const int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        printf("ERROR: aclrtSetDevice ret=%d\n", (int32_t)ret);
        return ret;
    }
    int64_t aicCoreNum = 0;
    int64_t aivCoreNum = 0;
    aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_AICORE_CORE_NUM, &aicCoreNum);
    aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &aivCoreNum);
    printf("core num: AIC=%ld AIV=%ld\n", aicCoreNum, aivCoreNum);

    // ── tiling 组装（plain struct；3 份 TCubeTiling 由 CANN MatmulApiTiling 产出）──
    FlcegMemsaveTiling td;
    memset(&td, 0, sizeof(td));
    td.bt = bt;
    td.btPad = btPad;
    td.v = v;
    td.h = h;
    // vector tiling：cb 自适应（8 对齐 → FP32 行 32B 对齐）
    uint32_t cb = static_cast<uint32_t>(v < FlcegMemsaveProbe::FLCEG_PROBE_CB_MAX
                                            ? AlignUp(v, 8) : FlcegMemsaveProbe::FLCEG_PROBE_CB_MAX);
    if (cb > v) {
        cb = static_cast<uint32_t>(v);
    }
    td.vecBtTile = FlcegMemsaveProbe::FLCEG_PROBE_RB;
    td.vecVTile = cb;
    td.vecRowCnt = static_cast<uint32_t>((bt + td.vecBtTile - 1) / td.vecBtTile);
    td.vecRowTail = static_cast<uint32_t>(bt - (td.vecRowCnt - 1) * td.vecBtTile);
    td.vecColCnt = static_cast<uint32_t>((v + cb - 1) / cb);
    td.vecColTail = static_cast<uint32_t>(v - (td.vecColCnt - 1) * cb);
    td.maskBytes = static_cast<uint32_t>((bt + 7) >> 3);
    const uint32_t totalVecTiles = td.vecRowCnt * td.vecColCnt;
    td.vecGrid = (aivCoreNum > 0 && static_cast<uint64_t>(aivCoreNum) < totalVecTiles)
                     ? static_cast<uint32_t>(aivCoreNum) : totalVecTiles;

    // fwd：M=btPad N=V K=H；B=weight^T（N 维不切）；A=input M 块切分；C=FP32（logits 精度面，AP-007）
    if (!CalcCubeTiling({static_cast<int32_t>(btPad), static_cast<int32_t>(v), static_cast<int32_t>(h),
                         /*transA=*/false, /*transB=*/true, matmul_tiling::DataType::DT_FLOAT},
                        /*forcedSingleCoreM=*/0, /*forcedSingleCoreN=*/static_cast<int32_t>(v), td.fwdT)) {
        return -1;
    }
    td.fwdMCnt = static_cast<uint32_t>((btPad + td.fwdT.singleCoreM - 1) / td.fwdT.singleCoreM);
    // dgrad：M=btPad N=H K=V；双非转（M 块切分、N 维不切）；C=FP16
    if (!CalcCubeTiling({static_cast<int32_t>(btPad), static_cast<int32_t>(h), static_cast<int32_t>(v),
                         /*transA=*/false, /*transB=*/false, matmul_tiling::DataType::DT_FLOAT16},
                        /*forcedSingleCoreM=*/0, /*forcedSingleCoreN=*/static_cast<int32_t>(h), td.dgradT)) {
        return -1;
    }
    td.dgradMCnt = static_cast<uint32_t>((btPad + td.dgradT.singleCoreM - 1) / td.dgradT.singleCoreM);
    // wgrad：M=V N=H K=btPad；A=U^T（M/N 维均不切 → 单块）；C=FP16
    if (!CalcCubeTiling({static_cast<int32_t>(v), static_cast<int32_t>(h), static_cast<int32_t>(btPad),
                         /*transA=*/true, /*transB=*/false, matmul_tiling::DataType::DT_FLOAT16},
                        /*forcedSingleCoreM=*/static_cast<int32_t>(v),
                        /*forcedSingleCoreN=*/static_cast<int32_t>(h), td.wgradT)) {
        return -1;
    }
    DumpCubeTiling("fwd", td.fwdT);
    DumpCubeTiling("dgrad", td.dgradT);
    DumpCubeTiling("wgrad", td.wgradT);
    printf("blocks: fwdMCnt=%u vecTiles=%u(vecGrid=%u) dgradMCnt=%u(+1 wgrad)\n", td.fwdMCnt, totalVecTiles,
           td.vecGrid, td.dgradMCnt);

    // ── 输入读入（host）──
    const size_t inBytes = static_cast<size_t>(btPad * h * sizeof(uint16_t));   // input 已按 btPad 补零
    const size_t wBytes = static_cast<size_t>(v * h * sizeof(uint16_t));
    const size_t gradBytes = static_cast<size_t>(bt * sizeof(float));
    const size_t maskBytes = static_cast<size_t>(td.maskBytes);
    const size_t idxBytes = static_cast<size_t>(bt * sizeof(int64_t));
    std::vector<uint8_t> inHost, wHost, gradHost, maskHost, idxHost, lmaxHost, lsumHost;
    if (!ReadBin(caseDir + "/input.bin", inBytes, inHost) ||
        !ReadBin(caseDir + "/weight.bin", wBytes, wHost) ||
        !ReadBin(caseDir + "/grad.bin", gradBytes, gradHost) ||
        !ReadBin(caseDir + "/target_mask.bin", maskBytes, maskHost) ||
        !ReadBin(caseDir + "/masked_target.bin", idxBytes, idxHost) ||
        !ReadBin(caseDir + "/logits_max.bin", gradBytes, lmaxHost) ||
        !ReadBin(caseDir + "/sum_exp.bin", gradBytes, lsumHost)) {
        return -1;
    }

    // ── device 内存 ──
    DevBuf inD, wD, gradD, maskD, idxD, lmaxD, lsumD, logitsD, uD, igD, wgD, tilingD;
    const size_t logitsBytes = static_cast<size_t>(btPad * v * sizeof(float));
    const size_t uBytes = static_cast<size_t>(btPad * v * sizeof(uint16_t));
    const size_t igBytes = static_cast<size_t>(btPad * h * sizeof(uint16_t));
    const size_t wgBytes = static_cast<size_t>(v * h * sizeof(uint16_t));
    if (!(MallocDev(inD, inBytes) && MallocDev(wD, wBytes) && MallocDev(gradD, gradBytes) &&
          MallocDev(maskD, maskBytes) && MallocDev(idxD, idxBytes) && MallocDev(lmaxD, gradBytes) &&
          MallocDev(lsumD, gradBytes) && MallocDev(logitsD, logitsBytes) && MallocDev(uD, uBytes) &&
          MallocDev(igD, igBytes) && MallocDev(wgD, wgBytes) &&
          MallocDev(tilingD, sizeof(td)))) {
        printf("ERROR: device malloc failed\n");
        return -1;
    }
    // U workspace 清零：补零行 [BT, btPad) 保持全 0（wgrad K=btPad 的补零 K 项贡献 0；
    // 避免未初始化位模式 NaN×0 传播）
    aclrtMemset(uD.ptr, uBytes, 0, uBytes);

    auto H2D = [&](void* dst, const std::vector<uint8_t>& host) {
        return aclrtMemcpy(dst, host.size(), host.data(), host.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
               ACL_SUCCESS;
    };
    if (!(H2D(inD.ptr, inHost) && H2D(wD.ptr, wHost) && H2D(gradD.ptr, gradHost) &&
          H2D(maskD.ptr, maskHost) && H2D(idxD.ptr, idxHost) && H2D(lmaxD.ptr, lmaxHost) &&
          H2D(lsumD.ptr, lsumHost) &&
          aclrtMemcpy(tilingD.ptr, sizeof(td), &td, sizeof(td), ACL_MEMCPY_HOST_TO_DEVICE) ==
               ACL_SUCCESS)) {
        printf("ERROR: H2D memcpy failed\n");
        return -1;
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // ── 段1：fwdGemm（logits FP32 直写 workspace）──
    auto t0 = std::chrono::steady_clock::now();
    flceg_fwd_gemm_launch(stream, inD.ptr, wD.ptr, logitsD.ptr, tilingD.ptr, td.fwdMCnt);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        printf("ERROR: fwd sync failed\n");
        return -1;
    }
    printf("[stage1 fwdGemm] %.3f ms\n", MsSince(t0));

    // ── 段2：省显存 prologue Vector 链（softmax 重建 + 更新链 → U 物化）──
    t0 = std::chrono::steady_clock::now();
    flceg_memsave_vector_launch(stream, logitsD.ptr, gradD.ptr, lmaxD.ptr, lsumD.ptr, maskD.ptr,
                                idxD.ptr, uD.ptr, tilingD.ptr, td.vecGrid);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        printf("ERROR: vector sync failed\n");
        return -1;
    }
    printf("[stage2 vector] %.3f ms\n", MsSince(t0));

    // ── 段3：双反向 GEMM（dgrad M 块 + wgrad 单块）──
    t0 = std::chrono::steady_clock::now();
    const uint32_t bwdBlocks = td.dgradMCnt + 1;
    flceg_bwd_gemm_launch(stream, uD.ptr, inD.ptr, wD.ptr, igD.ptr, wgD.ptr, tilingD.ptr, bwdBlocks);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        printf("ERROR: bwd sync failed\n");
        return -1;
    }
    printf("[stage3 bwdGemm] %.3f ms\n", MsSince(t0));

    // ── 输出 D2H（inputGradOut 仅取前 BT 行；补零行 [BT,btPad) 不属于输出契约）──
    const size_t igOutBytes = static_cast<size_t>(bt * h * sizeof(uint16_t));
    std::vector<uint8_t> igHost(igOutBytes);
    std::vector<uint8_t> wgHost(wgBytes);
    if (aclrtMemcpy(igHost.data(), igOutBytes, igD.ptr, igOutBytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS ||
        aclrtMemcpy(wgHost.data(), wgBytes, wgD.ptr, wgBytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS) {
        printf("ERROR: D2H memcpy failed\n");
        return -1;
    }
    if (!WriteFile(caseDir + "/output/input_grad.bin", igHost.data(), igOutBytes) ||
        !WriteFile(caseDir + "/output/weight_grad.bin", wgHost.data(), wgBytes)) {
        printf("ERROR: write output failed\n");
        return -1;
    }
    printf("outputs written: %s/output/{input_grad,weight_grad}.bin\n", caseDir.c_str());

    aclrtFree(inD.ptr); aclrtFree(wD.ptr); aclrtFree(gradD.ptr); aclrtFree(maskD.ptr);
    aclrtFree(idxD.ptr); aclrtFree(lmaxD.ptr); aclrtFree(lsumD.ptr); aclrtFree(logitsD.ptr);
    aclrtFree(uD.ptr); aclrtFree(igD.ptr); aclrtFree(wgD.ptr); aclrtFree(tilingD.ptr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    printf("=== probe done ===\n");
    return 0;
}
