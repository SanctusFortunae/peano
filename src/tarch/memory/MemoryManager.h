// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/logging/Log.h"
#include "tarch/memory/AllocationMode.h"
#include "tarch/multicore/BooleanSemaphore.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace tarch {
  namespace memory {
    class MemoryManager;
  }
} // namespace tarch

/**
 * Singleton that manages persistent memory in main memory
 *
 * The idea is that this is basically a heap rep and that code requiring memory
 * over and over again does not allocate this memory but instead grabs it from
 * here. free() does not return memory to the operating system (or to the C
 * library): The manager keeps the block and hands it out again to the next
 * request of the same size.
 *
 * Peano codes allocate big arrays of only a few different sizes, such as the
 * data of cells and faces, at a high rate, often on one thread, and release them
 * on another one. With glibc's malloc, such a pattern
 * leaves a lot of free memory stuck within the per-thread arenas, i.e. the
 * memory footprint of a code can be way bigger than the memory it actually
 * uses.
 *
 * The manager serves Peano's data management: the data classes which the
 * Python API generates for cells and faces, the arrays of exahype2::CellData
 * and the exchange buffers of the stacks draw their memory from it. They ask
 * tarch::allocateMemory() for tarch::memory::AllocationMode::Recycle. Without
 * this flag, tarch::allocateMemory() is a plain allocation through the system,
 * i.e. compute kernels decide themselves how they handle their memory.
 *
 * The manager is the base class of tarch::accelerator::GPUMemoryManager. It
 * holds all of the bookkeeping. A subclass only has to specify where new
 * pages (memory blocks) come from and how they are returned, see
 * acquirePage() and releasePage().
 *
 * The syntax is the one of the GPUMemoryManager without the device argument.
 * The bookkeeping distinguishes memory spaces through a DeviceKey, as the
 * subclass has to keep the pages of different devices apart. The routines of
 * this class use tarch::accelerator::Device::HostDevice. A subclass declares
 * its own allocate(), allocateRawData() and free() which accept a device. They
 * hide the ones of this class. Do not call the latter on a subclass through a
 * reference to this class.
 *
 * Each request states a tarch::memory::AllocationMode: Recycle (default) pools
 * the memory, Native passes the request on to the system, which helps to find
 * out whether the pool matters for a code, and lets tools such as valgrind see
 * each allocation.
 *
 * All operations are thread-safe.
 *
 * The path of an allocation through the manager and its subclass:
 *
 * @dot
 * digraph MemoryManager {
 *   rankdir=LR;
 *   node [shape=box, fontsize=10];
 *   central [label="tarch::allocateMemory(...,\nAllocationMode::Recycle)"];
 *   device  [label="GPUMemoryManager::allocate()"];
 *   mode    [label="AllocationMode?"];
 *   grab    [label="grabPage()"];
 *   free    [label="free page of\nthis size?"];
 *   recycle [label="recycle it"];
 *   acquire [label="acquirePage()"];
 *   host    [label="new[]"];
 *   gpu     [label="omp_target_alloc() or\nsycl::malloc_device()"];
 *   central -> mode;
 *   device  -> mode;
 *   mode    -> grab    [label="Recycle"];
 *   mode    -> acquire [label="Native"];
 *   grab    -> free;
 *   free    -> recycle [label="yes"];
 *   free    -> acquire [label="no"];
 *   acquire -> host    [label="MemoryManager"];
 *   acquire -> gpu     [label="GPUMemoryManager"];
 * }
 * @enddot
 *
 * With Recycle, free() only moves a page back into the free pages of its size.
 * With Native, it invokes releasePage(). Why we pool,
 * what we have measured and which tuning we have tried and rejected is recorded
 * in the architecture decision records in src/tarch/memory/adrs.
 */
class tarch::memory::MemoryManager {
  protected:
    /**
     * Identifies a memory space. For main memory and OpenMP offloading, it is
     * the device number. The SYCL variant of the GPUMemoryManager uses the
     * address of the queue.
     */
    typedef std::intptr_t DeviceKey;

  private:
    static tarch::logging::Log _log;

    /**
     * Map of free pages (memory blocks) per size.
     */
    typedef std::unordered_map<std::size_t, std::vector<void*>> FreePages;

    /**
     * Counterpart of FreePages, i.e. map of memory blocks (addresses) onto
     * sizes.
     */
    typedef std::unordered_map<void*, std::size_t> UsedPages;

    struct DeviceMemory {
      FreePages freePages;
      UsedPages usedPages;
    };

    /**
     * Map from device onto memory
     */
    std::map<DeviceKey, DeviceMemory> _deviceMemory;

    mutable tarch::multicore::BooleanSemaphore _semaphore;

    /**
     * Bytes which have been acquired and not been released, no matter whether
     * the corresponding pages are in use or wait for their next use.
     */
    std::size_t _allocatedMemory{0};

    /**
     * Bytes which are in use at the moment.
     */
    std::size_t _usedMemory{0};

    std::size_t _maxUsedMemory{0};

  protected:
    MemoryManager() = default;

    /**
     * Create a new page through the system's routines. With
     * AllocationMode::Recycle, the caller holds the manager's semaphore. With
     * AllocationMode::Native, it does not, i.e. the routine has to be
     * thread-safe.
     *
     * @return Pointer to size bytes, aligned to AlignmentOnHeap in main
     *   memory. It must not be nullptr.
     */
    virtual void* acquirePage(std::size_t size, DeviceKey device);

    /**
     * Counterpart of acquirePage().
     */
    virtual void releasePage(void* page, DeviceKey device);

    /**
     * Grab a page of a given size, i.e. recycle a free one or invoke
     * acquirePage(), and bookmark it as used. If a new page has the address
     * of one which we consider to be in use, someone has released the latter
     * without free(). We report this, as the manager would otherwise file the
     * page under a wrong size later on.
     */
    void* grabPage(std::size_t size, DeviceKey device);

    /**
     * Hand a page back to the manager, such that grabPage() can reuse it.
     */
    void returnPage(void* page, DeviceKey device);

    /**
     * Serve a request on a memory space, see allocateRawData(). With Recycle,
     * this is grabPage(), with Native acquirePage().
     */
    void* allocateOnDevice(
      std::size_t size, DeviceKey device, AllocationMode mode
    );

    /**
     * Counterpart of allocateOnDevice(). Passing in a nullptr is fine. In
     * builds with PeanoDebug>=1, we report a recycled page which is freed as
     * Native one.
     */
    void freeOnDevice(void* pointer, DeviceKey device, AllocationMode mode);

  public:
    MemoryManager(const MemoryManager& copy)            = delete;
    MemoryManager& operator=(const MemoryManager& copy) = delete;

    /**
     * A subclass which overwrites releasePage() has to call clear() within its
     * own destructor: When we are within the destructor of the base class, the
     * overwritten routine is not available anymore.
     */
    virtual ~MemoryManager();

    /**
     * The instance is never destroyed. Objects with static storage duration
     * free memory while the program shuts down, and the order of these
     * destructions is not defined.
     */
    static MemoryManager& getInstance();

    /**
     * @param size Count of block, i.e. number of doubles
     */
    template <class T>
    T* allocate(
      std::size_t size, AllocationMode mode = AllocationMode::Recycle
    );

    /**
     * Return a pointer to new data of size bytes.
     *
     * This operation is thread-safe. The data is not initialised, and it is
     * aligned to AlignmentOnHeap.
     *
     * With AllocationMode::Native, the data stems from an aligned new[]. The
     * remainder of this description refers to AllocationMode::Recycle.
     *
     * The routine tries to recycle data that has been allocated before. If
     * this is not successful, it acquires new data and then hands out this new
     * data.
     *
     * In builds with PeanoDebug>=1, we fill the data with ones bit by bit, i.e.
     * every floating-point value is not a number. Tools such as valgrind do not
     * recognise that code reads a recycled page before it writes to it, as the
     * page has been written to before. With the poisoned data, such a bug shows
     * up. We do this in this routine only, as the pages of a subclass may not
     * be accessible from the host.
     *
     * We round size up to the next multiple of AlignmentOnHeap. We never hand
     * out a block which is bigger than that: Most Peano codes work with rather
     * regular chunks of data, and if we used big chunks to host smaller data
     * footprints, we would run the risk to fragment the memory.
     *
     * Before we return the address of the new data, we memorise it as booked
     * data and store the size corresponding to it. This is important: When we
     * return the data through free(), we have to look up what the underlying
     * size is and bucket sort the pointer for reusage appropriately.
     */
    void* allocateRawData(
      std::size_t size, AllocationMode mode = AllocationMode::Recycle
    );

    /**
     * With AllocationMode::Recycle, free does not actually free data, but
     * instead hands the memory block back to the singleton, such that the next
     * allocateRawData() call can reuse the memory region. With
     * AllocationMode::Native, it releases the data through delete[].
     *
     * The pointer has to stem from this manager, and mode has to be the one of
     * its allocation. It is an error to pass in data which has been created
     * via new or malloc, and data from this manager must not be released via
     * delete or std::free(). Passing in a nullptr is fine.
     */
    void free(void* pointer, AllocationMode mode = AllocationMode::Recycle);

    /**
     * Idempotent function
     *
     * Release all pages which are not in use. Pages which are in use remain
     * valid, and you can still hand them back via free().
     */
    void clear();

    /**
     * @return Bytes held by the manager, i.e. used and free pages.
     */
    std::size_t getAllocatedMemory() const;

    /**
     * @return Bytes which are in use at the moment.
     */
    std::size_t getUsedMemory() const;

    std::string toString() const;

    static void copyData(void* destination, void* source, std::size_t length);
};

#include "tarch/memory/MemoryManager.cpph"
