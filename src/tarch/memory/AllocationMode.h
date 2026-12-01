// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

namespace tarch {
  namespace memory {
    /**
     * How tarch::memory::MemoryManager and its subclasses serve a request. A
     * block has to be freed with the mode with which it has been allocated.
     */
    enum class AllocationMode {
      /**
       * free() keeps the block within the manager, which hands it out again to
       * the next request of the same size.
       */
      Recycle,
      /**
       * The request maps directly onto the system's routines: new[] and
       * delete[] in main memory, the OpenMP or SYCL routines on a device. The
       * manager does not book the block, i.e. it does not count it either.
       */
      Native
    };
  } // namespace memory
} // namespace tarch
