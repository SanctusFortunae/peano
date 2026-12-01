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
  void* page, std::size_t, DeviceKey device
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
