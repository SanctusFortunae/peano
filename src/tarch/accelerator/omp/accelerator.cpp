#include "tarch/accelerator/accelerator.h"

#include "tarch/Assertions.h"
#include "tarch/memory/MemoryManager.h"

#if defined(GPUOffloadingOMP)

void* tarch::internal::allocateRawData(
  std::size_t     size,
  MemoryLocation  location,
  int             /*device*/
) {
  void* data = nullptr;
  assertion2(size > 0, size, toString(location));

  switch (location) {
  case MemoryLocation::Heap:
  case MemoryLocation::ManagedSharedAcceleratorDeviceMemory:
    data = tarch::memory::MemoryManager::getInstance().allocateRawData(size, accelerator::Device::HostDevice);
    break;
  }

  assertion(data);
  return data;
}

void tarch::freeMemory(
  void*           data,
  MemoryLocation  location,
  int             /*device*/
) {
  switch (location) {
  case MemoryLocation::Heap:
  case MemoryLocation::ManagedSharedAcceleratorDeviceMemory:
    if (data != nullptr) {
      tarch::memory::MemoryManager::getInstance().free(data, accelerator::Device::HostDevice);
      data = nullptr;
    }
    break;
  }
}

#endif // defined(GPUOffloadingOMP)
