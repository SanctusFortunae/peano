// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#ifndef GPU_MEMORY_MANAGER_H
#define GPU_MEMORY_MANAGER_H

#include "tarch/multicore/multicore.h"

#include "tarch/memory/MemoryManager.h"

namespace tarch {
  namespace accelerator {
    class GPUMemoryManager;
    #if defined(GPUOffloadingSYCL)
    typedef ::sycl::queue& DeviceType;
    #else
    typedef int DeviceType;
    #endif
  }
}

/**
 * Singleton that manages persistent memory on the GPUs
 *
 * The idea is that this is basically a heap rep for the GPU and that code
 * requiring GPU memory does not allocate this memory but instead grabs it
 * from here. As it is not freed afterwards, we avoid overheads that arise
 * from frequent re-allocation.
 *
 * It seems that memory allocation on GPUs is very slow with most OMP runtimes.
 * Therefore, it is reasonable to manage the GPU memory in the user space.
 *
 * All the bookkeeping is inherited from tarch::memory::MemoryManager, see
 * there for the semantics of allocate(), allocateRawData(), free(),
 * tarch::memory::AllocationMode and clear(). This class says where device pages
 * come from, and it offers variants of allocate(), allocateRawData(), free()
 * and copyData() which accept a device. These hide the ones of the base class,
 * i.e. a call without a device does not compile. A device is a number with
 * OpenMP and a queue with SYCL. The pointers handed out are device pointers,
 * i.e. do not use them on the host (unless the code uses unified shared
 * memory).
 */
class tarch::accelerator::GPUMemoryManager:
  public tarch::memory::MemoryManager {
  private:
    GPUMemoryManager() = default;

    /**
     * The key under which the base class books the pages of a device.
     */
    static DeviceKey toKey(DeviceType device);

  protected:
    void* acquirePage(std::size_t size, DeviceKey device) override;
    void  releasePage(void* page, DeviceKey device) override;

  public:
    /**
     * Invoke clear().
     */
    virtual ~GPUMemoryManager();

    static GPUMemoryManager& getInstance();

    /**
     * @param size Count of block, i.e. number of doubles
     */
    template <class T>
    T* allocate(
      std::size_t                   size,
      DeviceType                    device,
      tarch::memory::AllocationMode mode
      = tarch::memory::AllocationMode::Recycle
    );

    void* allocateRawData(
      std::size_t                   size,
      DeviceType                    device,
      tarch::memory::AllocationMode mode
      = tarch::memory::AllocationMode::Recycle
    );

    void free(
      void*                         devicePointer,
      DeviceType                    device,
      tarch::memory::AllocationMode mode
      = tarch::memory::AllocationMode::Recycle
    );

    static void copyData(
      void*      destination,
      void*      source,
      size_t     length,
      DeviceType destinationDevice,
      DeviceType sourceDevice
    );
};

#include "tarch/accelerator/GPUMemoryManager.cpph"

#endif
