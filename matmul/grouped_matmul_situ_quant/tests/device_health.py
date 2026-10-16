# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Shared device preflight/failure classification; does not reset a device."""
import re


DEVICE_FAILURE_EXIT = 2


class DevicePreflightError(RuntimeError):
    pass


def is_device_failure(error):
    text = str(error)
    return isinstance(error, DevicePreflightError) or bool(re.search(
        r"\b507\d{3}\b|E39004|AICPU_Scheduler_Init_Failed|aicore exception|"
        r"device error type|Failed to start the device|TsdOpen failed",
        text, re.IGNORECASE))


def preflight_device(torch, device=0):
    """Exercise init, allocation, H2D, stream sync and D2H, outside timing.

    is_available()/get_device_name() alone do not establish runtime health.
    A new process cannot repair a device/service-level fault.
    """
    print(f"[DEVICE-PREFLIGHT] npu:{device}: init/allocation/copy/sync", flush=True)
    try:
        torch.npu.set_device(device)
        probe = torch.tensor([17, 93], dtype=torch.int32).to(f"npu:{device}")
        torch.npu.synchronize()
        if probe.cpu().tolist() != [17, 93]:
            raise RuntimeError("device probe round-trip mismatch")
    except Exception as exc:
        raise DevicePreflightError(
            "Device preflight failed BEFORE custom operators; no shape accuracy or performance "
            "was tested. Stop and have the device/service recovered through the normal "
            "administrator procedure; restarting Python alone may not recover it. "
            f"Original error: {exc}") from exc
    print("[DEVICE-PREFLIGHT-PASS] no custom operator executed", flush=True)


def report_device_failure(stage):
    print(f"[DEVICE-FAILURE] {stage}; remaining cases/timing NOT RUN. "
          "Preserve the FIRST fault log. A fresh Python process does not guarantee device recovery. "
          "This script does not reset devices or stop other users' processes.", flush=True)
