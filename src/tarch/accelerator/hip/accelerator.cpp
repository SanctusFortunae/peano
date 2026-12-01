#include "tarch/accelerator/accelerator.h"

#include "tarch/Assertions.h"
#include "tarch/memory/MemoryManager.h"

#if defined(GPUOffloadingHIP) && defined(__HIPCC__)

/**
 * Will be needed to couple HIP with OpenMP for AMD GPUs.
 */
#include <hip/hip_runtime.h>

void tarch::gpuAbort() {}

void* tarch::internal::allocateRawData(
  std::size_t           size,
  MemoryLocation        location,
  int                   device
) {
  void* data = nullptr;
  assertion2(size > 0, size, toString(location));

  // TODO: Use HIP routines
  switch (location) {
  case MemoryLocation::Heap:
  case MemoryLocation::ManagedSharedAcceleratorDeviceMemory:
    data = tarch::memory::MemoryManager::getInstance().allocateRawData(size, accelerator::Device::HostDevice);
    break;
  }

  assertion(data);
  return data;
}

void tarch::freeMemory(void* data, MemoryLocation location, int device) {
  // TODO: Use HIP routines
  switch (location) {
  case MemoryLocation::Heap:
  case MemoryLocation::ManagedSharedAcceleratorDeviceMemory:
    if (data!=nullptr) {
      tarch::memory::MemoryManager::getInstance().free(data, accelerator::Device::HostDevice);
    }
    break;
  }
}

#endif
