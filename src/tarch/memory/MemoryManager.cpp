#include "tarch/memory/MemoryManager.h"

#include "tarch/accelerator/accelerator.h"
#include "tarch/Assertions.h"
#include "tarch/compiler/CompilerSpecificSettings.h"
#include "tarch/multicore/Lock.h"

#include <cstdlib>
#include <cstring>
#include <sstream>

tarch::logging::Log tarch::memory::MemoryManager::_log(
  "tarch::memory::MemoryManager"
);

tarch::memory::MemoryManager& tarch::memory::MemoryManager::getInstance() {
  static tarch::memory::MemoryManager* singleton
    = new tarch::memory::MemoryManager();
  return *singleton;
}

tarch::memory::MemoryManager::~MemoryManager() { clear(); }

void* tarch::memory::MemoryManager::acquirePage(
  std::size_t size, [[maybe_unused]] DeviceKey device
) {
  return std::aligned_alloc(AlignmentOnHeap, size);
}

void tarch::memory::MemoryManager::releasePage(
  void*                        page,
  [[maybe_unused]] std::size_t size,
  [[maybe_unused]] DeviceKey   device
) {
  std::free(page);
}

void* tarch::memory::MemoryManager::grabPage(
  std::size_t size, DeviceKey device
) {
  assertion1(size > 0, device);

  tarch::multicore::Lock lock(_semaphore);

  DeviceMemory&       deviceMemory = _deviceMemory[device];
  std::vector<void*>& freePages    = deviceMemory.freePages[size];

  void* result = nullptr;
  if (freePages.empty()) {
    result = acquirePage(size, device);
    assertion2(result != nullptr, size, device);
    _allocatedMemory += size;
  } else {
    result = freePages.back();
    freePages.pop_back();
  }

  const bool isNewEntry = deviceMemory.usedPages.emplace(result, size).second;
  if (not isNewEntry) {
    logError(
      "grabPage()",
      "got pointer "
        << result << " on device " << device << " which is already in use. "
        << "Has it been released through std::free() or delete[]?"
    );
    assertion2(false, result, device);
  }

  _usedMemory += size;
  _maxUsedMemory = std::max(_maxUsedMemory, _usedMemory);

  return result;
}

void tarch::memory::MemoryManager::returnPage(void* page, DeviceKey device) {
  tarch::multicore::Lock lock(_semaphore);

  DeviceMemory& deviceMemory = _deviceMemory[device];
  auto          usedPage     = deviceMemory.usedPages.find(page);

  if (usedPage == deviceMemory.usedPages.end()) {
    logError(
      "returnPage()",
      "pointer " << page << " on device " << device
                 << " has not been allocated through this manager"
    );
    assertion2(false, page, device);
    return;
  }

  const std::size_t size = usedPage->second;
  deviceMemory.usedPages.erase(usedPage);
  deviceMemory.freePages[size].push_back(page);
  _usedMemory -= size;
}

void* tarch::memory::MemoryManager::allocateRawData(
  std::size_t size, int device
) {
  const std::size_t pageSize = tarch::padSizeToAlignment(size, AlignmentOnHeap);
  void*             result   = grabPage(pageSize, device);
  #if PeanoDebug >= 1
  std::memset(result, 0xFF, pageSize);
  #endif
  return result;
}

void tarch::memory::MemoryManager::free(void* pointer, int device) {
  if (pointer != nullptr) {
    returnPage(pointer, device);
  }
}

void tarch::memory::MemoryManager::clear() {
  tarch::multicore::Lock lock(_semaphore);

  for (auto& [device, deviceMemory] : _deviceMemory) {
    for (auto& [size, pages] : deviceMemory.freePages) {
      for (void* page : pages) {
        releasePage(page, size, device);
        _allocatedMemory -= size;
      }
      pages.clear();
    }
  }
}

std::size_t tarch::memory::MemoryManager::getAllocatedMemory() const {
  tarch::multicore::Lock lock(_semaphore);
  return _allocatedMemory;
}

std::size_t tarch::memory::MemoryManager::getUsedMemory() const {
  tarch::multicore::Lock lock(_semaphore);
  return _usedMemory;
}

std::string tarch::memory::MemoryManager::toString() const {
  tarch::multicore::Lock lock(_semaphore);

  std::ostringstream message;
  message
    << "(allocated=" << _allocatedMemory << ",used=" << _usedMemory
    << ",max-used=" << _maxUsedMemory << ")";
  return message.str();
}

void tarch::memory::MemoryManager::copyData(
  void* destination,
  void* source,
  std::size_t length,
  [[maybe_unused]] int destinationDevice,
  [[maybe_unused]] int sourceDevice
) {
  std::memcpy(destination, source, length);
}
