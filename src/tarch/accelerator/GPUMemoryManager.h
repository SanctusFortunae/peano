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
 * there for the semantics of allocate(), allocateRawData(), free() and
 * clear(). This class only says where device pages come from. The pointers
 * handed out are device pointers, i.e. do not use them on the host (unless
 * the code uses unified shared memory).
 *
 * With OpenMP, devices are identified by numbers, i.e. the inherited
 * signatures fit. With SYCL, devices are queues. The class then adds
 * overloads of the inherited routines which accept a queue.
 */
class tarch::accelerator::GPUMemoryManager:
  public tarch::memory::MemoryManager {
  private:
    GPUMemoryManager() = default;

  protected:
    void* acquirePage(std::size_t size, DeviceKey device) override;
    void  releasePage(void* page, std::size_t size, DeviceKey device) override;

  public:
    /**
     * Invoke clear().
     */
    virtual ~GPUMemoryManager();

    static GPUMemoryManager& getInstance();

    #if defined(GPUOffloadingSYCL)
    template <class T>
    T* allocate( std::size_t size, DeviceType device ) {
      return reinterpret_cast<T*>( allocateRawData(size * sizeof(T), device ) );
    }

    void* allocateRawData( std::size_t size, DeviceType device );

    void free(void* devicePointer, DeviceType device);
    #endif

    static void copyData(
      void*      destination,
      void*      source,
      size_t     length,
      DeviceType destinationDevice,
      DeviceType sourceDevice
    );
};

#endif
