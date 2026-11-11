/**
 * ChunkLoss kernel dispatcher: arch22 (910B/DAV_2201) KEEP + arch35 (950/DAV_3510).
 * Selected by AscendC platform macros at device compile time.
 */
#ifndef CHUNK_LOSS_KERNEL_H_
#define CHUNK_LOSS_KERNEL_H_

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310)
#include "arch35/chunk_loss_kernel.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/chunk_loss_kernel.h"
#else
#include "arch22/chunk_loss_kernel.h"
#endif

#endif // CHUNK_LOSS_KERNEL_H_
