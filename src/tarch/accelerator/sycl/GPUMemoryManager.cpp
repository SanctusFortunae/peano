#include "tarch/accelerator/GPUMemoryManager.h"

#if defined(GPUOffloadingSYCL)

#include "tarch/accelerator/accelerator.h"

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
  return ::sycl::malloc_device(size, *reinterpret_cast<::sycl::queue*>(device));
}

void tarch::accelerator::GPUMemoryManager::releasePage(
  void* page, std::size_t, DeviceKey device
) {
  ::sycl::free(page, *reinterpret_cast<::sycl::queue*>(device));
}

void* tarch::accelerator::GPUMemoryManager::allocateRawData(
  std::size_t size, ::sycl::queue& device
) {
  return grabPage(size, reinterpret_cast<DeviceKey>(&device));
}

void tarch::accelerator::GPUMemoryManager::free(
  void* devicePointer, ::sycl::queue& device
) {
  if (devicePointer != nullptr) {
    returnPage(devicePointer, reinterpret_cast<DeviceKey>(&device));
  }
}

void tarch::accelerator::GPUMemoryManager::copyData(
  void*  destination,
  void*  source,
  size_t length,
  ::sycl::queue& destinationDevice,
  ::sycl::queue&
) {
  destinationDevice.memcpy(destination, source, length).wait();
}

#endif
