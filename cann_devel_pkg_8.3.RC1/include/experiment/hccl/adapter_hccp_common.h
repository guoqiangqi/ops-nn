/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_INC_ADAPTER_HCCP_COMMON_H
#define HCCL_INC_ADAPTER_HCCP_COMMON_H

#include "hccl_common.h"
#include "hccl_ip_address.h"

#if T_DESC("ip管理", true)

enum DeviceIdType {
    DEVICE_ID_TYPE_PHY_ID = 0,
    DEVICE_ID_TYPE_SDID
};

#define SOCK_CONN_TAG_SIZE 192
struct SocketWlistInfo {
    union hccl::HcclInAddr remoteIp; /**< IP address of remote */
    unsigned int connLimit; /**< limit of white list */
    char tag[SOCK_CONN_TAG_SIZE]; /**< tag used for whitelist must ended by '\0' */
};

struct SocketEventInfo {
    u32 event;
    FdHandle fdHandle;
};

enum class HcclEpollEvent {
    HCCL_EPOLLIN = 0,
    HCCL_EPOLLOUT,
    HCCL_EPOLLPRI,
    HCCL_EPOLLERR,
    HCCL_EPOLLHUP,
    HCCL_EPOLLET,
    HCCL_EPOLLONESHOT,
    HCCL_EPOLLOUT_LET_ONESHOT,
    HCCL_EPOLLINVALD
};

HcclResult hrtRaGetSingleSocketVnicIpInfo(u32 phy_id, DeviceIdType deviceIdType, u32 deviceId,
    hccl::HcclIpAddress &vnicIP);
HcclResult hrtGetHostIf(
    std::vector<std::pair<std::string, hccl::HcclIpAddress>> &hostIfs, u32 devPhyId = 0); // key: if name, value ip addr
HcclResult hrtRaGetDeviceIP(u32 devicePhyId, std::vector<hccl::HcclIpAddress> &ipAddr);
HcclResult hrtRaGetDeviceAllNicIP(std::vector<std::vector<hccl::HcclIpAddress>> &ipAddr);
HcclResult GetIsSupSockBatchCloseImmed(u32 phyId, bool& isSupportBatchClose);

HcclResult hrtRaCreateEventHandle(s32 &eventHandle);
HcclResult hrtRaCtlEventHandle(s32 eventHandle, const FdHandle fdHandle, int opCode, HcclEpollEvent event);

HcclResult hrtRaWaitEventHandle(s32 eventHandle, std::vector<SocketEventInfo> &eventInfos, s32 timeOut,
    u32 maxEvents, u32 &eventsNum);
HcclResult H2DTlvInit(struct tlv_init_info *init_info, uint32_t tlv_handle_id, uint32_t *buffer_size,
    void **tlv_handle);
HcclResult H2DTlvRequest(void *tlv_handle, struct tlv_msg *send_msg, struct tlv_msg *recv_msg);
HcclResult H2DTlvDeinit(void **tlv_handle);
HcclResult hrtRaDestroyEventHandle(s32 &eventHandle);
#endif

#endif