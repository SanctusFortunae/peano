#include "tarch/accelerator/GPUMemoryManager.h"

#if defined(GPUOffloadingOMP)

#include <omp.h>
#include <cstdlib>
#include <cstring>

#if defined(OMPUnifiedSharedMemory)
#pragma omp requires unified_shared_memory
#endif

tarch::accelerator::GPUMemoryManager&
tarch::accelerator::GPUMemoryManager::getInstance() {
  static tarch::accelerator::GPUMemoryManager singleton;
  return singleton;
}

tarch::accelerator::GPUMemoryManager::~GPUMemoryManager() {
  clear();
}

tarch::accelerator::GPUMemoryManager::DeviceKey
tarch::accelerator::GPUMemoryManager::toKey(DeviceType device) {
  return device;
}

void* tarch::accelerator::GPUMemoryManager::allocateRawData(
  std::size_t size, DeviceType device, tarch::memory::AllocationMode mode
) {
  return allocateOnDevice(size, toKey(device), mode);
}

void tarch::accelerator::GPUMemoryManager::free(
  void* devicePointer, DeviceType device, tarch::memory::AllocationMode mode
) {
  freeOnDevice(devicePointer, toKey(device), mode);
}

void* tarch::accelerator::GPUMemoryManager::acquirePage(
  std::size_t size, DeviceKey device
) {
  #if defined(OMPUnifiedSharedMemory)
  return std::malloc(size);
  #else
  return omp_target_alloc(size, static_cast<int>(device));
  #endif
}

void tarch::accelerator::GPUMemoryManager::releasePage(
  void* page, DeviceKey device
) {
  #if defined(OMPUnifiedSharedMemory)
  std::free(page);
  #else
  omp_target_free(page, static_cast<int>(device));
  #endif
}

void tarch::accelerator::GPUMemoryManager::copyData(
  void*                          destination,
  void*                          source,
  size_t                         length,
  tarch::accelerator::DeviceType destinationDevice,
  tarch::accelerator::DeviceType sourceDevice
) {
  #if defined(OMPUnifiedSharedMemory)
  std::memcpy(destination, source, length);
  #else
  omp_target_memcpy(
    destination, source, length, 0, 0, destinationDevice, sourceDevice
  );
  #endif
}
#endif
