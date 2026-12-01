// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace tarch {
  namespace memory {
    namespace tests {
      class MemoryManagerTest;
    }
  } // namespace memory
} // namespace tarch

/**
 * Tests the tarch::memory::MemoryManager. The tests work with a subclass of
 * their own instead of the singleton, such that they neither depend on nor
 * affect other users of the manager. The subclass counts how many pages it
 * acquires and releases.
 */
class tarch::memory::tests::MemoryManagerTest: public tarch::tests::TestCase {
  private:
    void testRecyclePages();

    void testAlignmentAndPadding();

    void testSeparateDevices();

    void testClearKeepsUsedPages();

    void testDestructorOfSubclass();

    /**
     * One thread allocates, another one frees. This is the pattern of cell and
     * face data in Peano's task-based traversals.
     */
    void testConcurrentUse();

    void testCentralAllocationRoutines();

  public:
    MemoryManagerTest();

    virtual ~MemoryManagerTest() {}

    virtual void run() override;

    virtual void setUp() {}
};
