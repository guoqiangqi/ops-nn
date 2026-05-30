# aclnnCryptoAicpu

##

|                                                          |  |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |         |
| <term>Atlas A3 /Atlas A3 </term>     |         |
| <term>Atlas A2 /Atlas A2 </term>     |         |
| <term>Atlas 200I/500 A2 </term>                      |         |
| <term>Atlas </term>                             |         |
| <term>Atlas </term>                              |           |

##

- aicpu

   - spdm
   - (AES_CTR_128)
   -

- hostdevicehostdevicedevicedevicehostdevicehosthostcpudeviceaicpu

##

[](../../../docs/zh/context/.md) aclnnCryptoAicpuGetWorkspaceSizeworkspaceaclnnCryptoAicpu

```c++
aclnnStatus aclnnCryptoAicpuGetWorkspaceSize(
  const aclTensor      *key,
  const aclTensor      *keyLen,
  const aclTensor      *input,
  const aclTensor      *inputLen,
  aclTensor            *outputRef,
  const aclTensor      *iv,
  const aclTensor      *opConfig,
  aclTensor            *tagRefOptional,
  const aclTensor      *tagLenOptional,
  aclTensor            *aadRefOptional,
  const aclTensor      *aadLenOptional,
  aclTensor            *y,
  uint64_t             *workspaceSize,
  aclOpExecutor **executor)
```

```c++
aclnnStatus aclnnCryptoAicpu(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnCryptoAicpuGetWorkspaceSize

- ****

  <table style="undefined;table-layout: fixed; width: 1452px"><colgroup>
    <col style="width: 174px">
    <col style="width: 121px">
    <col style="width: 253px">
    <col style="width: 361px">
    <col style="width: 213px">
    <col style="width: 110px">
    <col style="width: 110px">
    <col style="width: 110px">
    </colgroup>
    <thead>
      <tr>
        <th></th>
        <th>/</th>
        <th></th>
        <th></th>
        <th></th>
        <th></th>
        <th>(shape)</th>
        <th>Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>key(aclTensor*)</td>
        <td></td>
        <td></td>
        <td></td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>keyLenaclTensor*</td>
        <td></td>
        <td></td>
        <td>
        </td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>input (aclTensor*) </td>
        <td></td>
        <td></td>
        <td>bodybody</td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>inputLen(aclTensor*)</td>
        <td></td>
        <td></td>
        <td> </td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>outputRef(aclTensor*)</td>
        <td>&</td>
        <td>/</td>
        <td> or </td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>iv (aclTensor*)</td>
        <td></td>
        <td>iv</td>
        <td></td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>opConfig (aclTensor*)</td>
        <td></td>
        <td></td>
        <td></td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>tag (aclTensor*)</td>
        <td>&</td>
        <td>tag</td>
        <td> or tag</td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>tagLen (aclTensor*)</td>
        <td></td>
        <td>/tag</td>
        <td>/tag</td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>aad (aclTensor*)</td>
        <td>&</td>
        <td></td>
        <td> or </td>
        <td>UINT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>aadLen (aclTensor*)</td>
        <td></td>
        <td>aad</td>
        <td>aad</td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>y (aclTensor*)</td>
        <td></td>
        <td></td>
        <td>/</td>
        <td>UINT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>workspaceSizeuint64_t*</td>
        <td></td>
        <td>Deviceworkspace</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executoraclOpExecutor**</td>
        <td></td>
        <td>op</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

- ****

  aclnnStatus[aclnn](../../../docs/zh/context/aclnn.md)



  <table style="undefined;table-layout: fixed;width: 1202px"><colgroup>
  <col style="width: 262px">
  <col style="width: 121px">
  <col style="width: 819px">
  </colgroup>
  <thead>
    <tr>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td></td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td></td>
    </tr>
  </tbody>
  </table>

## aclnnCryptoAicpu

- ****
  <table style="undefined;table-layout: fixed; width: 1154px"><colgroup>
  <col style="width: 153px">
  <col style="width: 121px">
  <col style="width: 880px">
  </colgroup>
  <thead>
    <tr>
      <th></th>
      <th>/</th>
      <th></th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td></td>
      <td>Deviceworkspace</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td></td>
      <td>DeviceworkspaceaclnnCryptoAicpuGetWorkspaceSize</td>
    </tr>
    <tr>
      <td>executor</td>
      <td></td>
      <td>op</td>
    </tr>
    <tr>
      <td>stream</td>
      <td></td>
      <td>Stream</td>
    </tr>
  </tbody>
  </table>

- ****

    aclnnStatus[aclnn](../../../docs/zh/context/aclnn.md)

##
- shape
  keyLeninputLen, tagLen, aadLen  shape  {1}
-
  keyLeninputLen, tagLen, aadLen  int32
-
  - aclnnCryptoAicpu

##

[](../../../docs/zh/context/.md)

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"

//
#include "aclnnop/aclnn_crypto.h"

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // ===================== 1.  =====================
    int32_t deviceId = 3;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // ===================== 2.  Tensor =====================
    //  shape
    std::vector<int64_t> shape_scalar = {1};       //  shape [1]
    std::vector<int64_t> key_shape_data = {16};        // key shape
    std::vector<int64_t> input_shape_data = {100};
    std::vector<int64_t> iv_shape_data = {32};
    std::vector<int64_t> shape_op_cfg = {4};
    std::vector<int64_t> shape_output = {16};      //  shape
    std::vector<int64_t> shape_y = {1};

    //
    void* keyDeviceAddr = nullptr;
    void* keyLenDeviceAddr = nullptr;
    void* inputDeviceAddr = nullptr;
    void* inputLenDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;
    void* ivDeviceAddr = nullptr;
    void* opConfigDeviceAddr = nullptr;
    // void* tagRefOptionalDeviceAddr = nullptr;
    // void* tagLenOptionalDeviceAddr = nullptr;
    // void* aadRefOptionalDeviceAddr = nullptr;
    // void* aadLenOptionalDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;


    // Tensor
    aclTensor* key = nullptr;
    aclTensor* keyLen = nullptr;
    aclTensor* input = nullptr;
    aclTensor* inputLen = nullptr;
    aclTensor* iv = nullptr;
    aclTensor* opConfig = nullptr;
    aclTensor* tagRefOptional = nullptr;
    aclTensor* tagLenOptional = nullptr;
    aclTensor* aadRefOptional = nullptr;
    aclTensor* aadLenOptional = nullptr;
    aclTensor* output = nullptr;
    aclTensor* y = nullptr;

    //  Tensor
    std::vector<uint8_t> keyHostData(16, 0x12);            // key
    std::vector<uint32_t> keyLenHostData = {16};           // key length
    std::vector<uint8_t> inputHostData(16, 0x34);         //
    std::vector<uint32_t> inputLenHostData = {16};         //
    std::vector<uint8_t> ivHostData(32, 0x56);            // iv
    std::vector<uint32_t> opConfigHostData = {1, 1, 1, 1};          //
    std::vector<uint8_t> outputHostData(16, 0);           //
    std::vector<uint8_t> yHostData = {0};           //

    // =====================  aclTensor =====================
    CreateAclTensor(keyHostData, key_shape_data, &keyDeviceAddr, ACL_UINT8, &key);
    CreateAclTensor(keyLenHostData, shape_scalar, &keyLenDeviceAddr, ACL_UINT32, &keyLen);
    CreateAclTensor(inputHostData, input_shape_data, &inputDeviceAddr, ACL_UINT8, &input);
    CreateAclTensor(inputLenHostData, shape_scalar, &inputLenDeviceAddr, ACL_UINT32, &inputLen);
    CreateAclTensor(ivHostData, iv_shape_data, &ivDeviceAddr, ACL_UINT8, &iv);
    CreateAclTensor(opConfigHostData, shape_op_cfg, &opConfigDeviceAddr, ACL_UINT32, &opConfig);
    CreateAclTensor(outputHostData, shape_output, &outputDeviceAddr, ACL_UINT8, &output);
    CreateAclTensor(yHostData, shape_y, &yDeviceAddr, ACL_UINT8, &y);

    // ===================== 3.  aclnnCrypto =====================
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    //  workspace
    ret = aclnnCryptoGetWorkspaceSize(
        key,
        keyLen,
        input,
        inputLen,
        output,
        iv,
        opConfig,
        key,
        keyLen,
        key,
        keyLen,
        y,
        &workspaceSize,
        &executor
    );
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCryptoGetWorkspaceSize failed\n"); return ret);

    //  workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc workspace failed\n"); return ret);
    }

    //
    ret = aclnnCrypto(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCrypto execute failed\n"); return ret);

    // ===================== 4.  =====================
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("stream sync failed %d \n", ret); return ret);

    // ===================== 5.  =====================
    auto outSize = GetShapeSize(shape_output);
    std::vector<uint8_t> result(outSize);
    ret = aclrtMemcpy(
        result.data(), outSize * sizeof(uint8_t),
        outputDeviceAddr, outSize * sizeof(uint8_t),
        ACL_MEMCPY_DEVICE_TO_HOST
    );

    LOG_PRINT("=== aclnnCrypto output result ===\n");
    for (int i = 0; i < outSize; i++) {
        LOG_PRINT("output[%d] = 0x%02x\n", i, result[i]);
    }

    std::vector<uint8_t> resultY(1);
    ret = aclrtMemcpy(
        resultY.data(), 1 * sizeof(uint8_t),
        yDeviceAddr, 1 * sizeof(uint8_t),
        ACL_MEMCPY_DEVICE_TO_HOST
    );

    LOG_PRINT("=== aclnnCrypto y result ===\n");
    for (int i = 0; i < 1; i++) {
        LOG_PRINT("y[%d] = 0x%02x\n", i, resultY[i]);
    }

    // ===================== 6.  =====================
    aclDestroyTensor(key);
    aclDestroyTensor(keyLen);
    aclDestroyTensor(input);
    aclDestroyTensor(inputLen);
    aclDestroyTensor(iv);
    aclDestroyTensor(opConfig);
    aclDestroyTensor(output);

    aclrtFree(keyDeviceAddr);
    aclrtFree(keyLenDeviceAddr);
    aclrtFree(inputDeviceAddr);
    aclrtFree(inputLenDeviceAddr);
    aclrtFree(ivDeviceAddr);
    aclrtFree(opConfigDeviceAddr);
    aclrtFree(outputDeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("aclnnCrypto test success!\n");
    return 0;
}
```

##



##
### 1.
cann/ops-ras/reliability/crypto
### 2. Pytorch AtenIR
### 3. AtenIR
### 4. HostAPI
### 5. HostAPI
:
1.  key, keyLen, input, inputLen, outputRef, iv, opConfig
2.
### 6.
