# ADR 0001: Pool the heap arrays in tarch::memory::MemoryManager

Status: accepted
Date: 2026-12-01

## Context

Peano codes allocate big arrays of a few sizes at a high rate: the data of cells and
faces which is not persistent, and the temporaries of the compute kernels. With
glibc's malloc, the memory footprint of such a code is much bigger than the memory it
uses, and it varies from run to run. `MALLOC_ARENA_MAX=2` helps with some codes, but
it is an environment variable which every user has to know about.

### Which allocations cause the problem

Single black hole (`rk4fd4`, regular grid, patch size 6, 8 threads), unchanged
binary, a preload library pools selected allocations only. Median peak resident memory
in MiB of 5 runs:

| pooled                              | producer-consumer-fusion | assembly-concatenation-fusion |
|-------------------------------------|--------------------------|-------------------------------|
| nothing (glibc)                     | 874 (806..954)           | 1270 (990..1445)              |
| all arrays of the data classes      | 628                      | 909                           |
| all but the stage inputs            | 779                      | 1047                          |
| all but the face updates            | 676                      | 992                           |
| all but the patches with halo       | 627                      | 995 (985..1550)               |
| kernel temporaries only             | 735 (666..948)           | 1088 (1047..1624)             |

(`CCZ4QStageInput` and the persistent `CCZ4Q` have the same size, i.e. "stage inputs"
covers both.) No single `new` is responsible. What matters are the arrays of the
generated cell and face data classes, the stage inputs most. The kernel temporaries
account for the most bytes (28 of 54 GiB in 13 time steps), but pooling them does not
change the footprint.

Mechanism (partly inferred): glibc raises its mmap threshold to the size of the biggest
block which has been freed, i.e. the arrays end up in arenas. An arena returns memory
to the operating system from its top only (and through `malloc_trim()`), and free
memory of one arena does not serve a thread which uses another one. We have not
separated these two effects.

## Decision

1. `tarch::memory::MemoryManager` recycles blocks of main memory.
   `tarch::accelerator::GPUMemoryManager` becomes its subclass. The base class holds
   the bookkeeping, a subclass overrides `acquirePage()` and `releasePage()` and
   declares the routines which accept a device. The interface of the base class has no
   device argument: in main memory it had no meaning (only `HostDevice` was ever
   passed in outside of tests). Internally, the bookkeeping still keys the blocks by
   device.
   Allocation and `free()` take an `AllocationMode`, both in the base class and in the
   subclass: `Recycle` (default) pools, `Native` maps directly onto (aligned) `new[]`
   and `delete[]`, or onto the OpenMP or SYCL routines. `free()` needs the mode too,
   so that a native block reaches the system without a look-up. Freeing with the
   wrong mode is an error: a native block freed as recycled one is reported as
   unknown; the reverse mistake is reported with `PeanoDebug>=1` only, and corrupts the
   bookkeeping otherwise.
2. `tarch::allocateMemory()` and `tarch::freeMemory()` serve
   `MemoryLocation::Heap` from the manager.
3. The temporaries which the kernel generators (dslhype, dslhype2) emit for host
   kernels keep `new[]` and `delete[]`, see below.

### How the expensive allocations use the manager

| allocation                                   | how                                                                 |
|----------------------------------------------|---------------------------------------------------------------------|
| arrays of cell and face data (generated)     | already call `tarch::allocateMemory()`, no change                   |
| temporaries of host kernels (dslhype, dslhype2) | not moved, see below                                           |
| temporaries of FV and MUSCL-Hancock Riemann loops, I&R kernels | already call `tarch::allocateMemory()` |
| device data (GPUMemoryManager)               | inherits the bookkeeping                                            |

Not moved: small objects (grid traversal events, MPI requests, control blocks of smart
pointers), which glibc serves well, and the initial data of TwoPunctures, which is
setup code. Accelerator kernels keep their allocation.

### The temporaries of the generated kernels

We moved them to the pool (commit `7a8904a7f`) and reverted this. They account for
the most bytes, but each is released by the thread which allocated it, soon after,
and glibc handles this well. In the single black hole, moving them

- does not change the memory footprint,
- costs 2 to 3 percent of the run time of `fusion` and of the run with AMR and load
  balancing (wall time 23.86 to 24.38 s and 73.7 to 76.1 s). Per-thread caches do
  not remove the cost in `fusion`, i.e. it is not the lock,
- changes the final snapshot by at most 7e-18 relative to max(1, value). With
  `-ffp-model=precise -ffp-contract=off` it is bit-identical, i.e. the compiler
  contracts the floating-point operations differently.

### Gains

Median of the peak resident memory (MiB) and of the wall time (s), single black hole
`rk4fd4`, release build with `-xHost`, 8 threads, without `MALLOC_ARENA_MAX`.
Regular grid: 13 time steps, 5 runs, one tree. AMR: one level, 17 time steps, 3 runs,
SpreadOut with 8 trees.

| case                                 | before          | pool            |
|--------------------------------------|-----------------|-----------------|
| producer-consumer-fusion             | 819 / 12.38     | 629 / 12.06     |
| fusion                               | 670 / 24.31     | 615 / 23.86     |
| assembly-concatenation-fusion        | 1431 / 12.01    | 910 / 11.74     |
| AMR + SpreadOut, producer-consumer-f. | 5088 / 75.9    | 4117 / 73.7     |

(The two series have been measured at different times: compare within a row only.)
The footprint of the pool varies by a few MiB between runs, the one of glibc by up to
hundreds of MiB. The wall times of `producer-consumer-fusion` and
`assembly-concatenation-fusion` jump between two levels on the test laptop
(about 12 and 15.5 s for one binary), i.e. we claim no speedup for them. With AMR and
SpreadOut, the pool holds 8 percent more than the code uses at most, in blocks of six
sizes.

### Tuning which we have tried and not adopted

A prototype with run time switches, 3 runs per setting: bookkeeping of the used blocks
in 64 separately locked parts; in addition per-thread caches of up to four free blocks
per size; in addition 2 MiB slabs, or 16 MiB slabs with transparent huge pages. None
of these lowers the footprint. Huge pages reduce the page faults by a factor of six to
sixteen, but they cost up to 10 percent more memory and gain no clear run time. The
other settings gain at most 3 percent (AMR case) and nothing in `fusion`. We keep the
manager with a single lock.

For comparison, the previous code with `libtbbmalloc_proxy` preloaded needs 672, 643,
969 and 4303 MiB in the four cases, i.e. more than the pool. It is 2.5 percent faster
than glibc in `fusion`.

### Alternatives

- `MALLOC_ARENA_MAX`: does not help all codes and it is outside of the code.
- Another allocator (jemalloc, tcmalloc, mimalloc, tbbmalloc): a further dependency.
  The branch `muc/exahype-optimised-spacetree` offers mimalloc as a CMake option.
- One contiguous buffer per data type with a slot per grid entity
  (`muc/exahype-memory-pool`, `tarch::accelerator::ChunkedMemoryPool`): gives
  contiguous data for batched kernels, but it requires grid entities with persistent
  slots, which that branch's grid engine has and Peano's stacks do not have.

## Ideas for further tuning

Not part of the decision. "Measured" refers to the measurements above.

1. **Allocate less.** The pool removes what glibc loses, not what the code uses. In
   the AMR case, the pool holds only 8 percent more than the code uses at most. The
   stage inputs and face updates matter most, so the next lever is the task graph:
   how long these temporaries live, i.e. over how many traversals.
2. **Per-thread scratch memory for the generated kernels**, sized once, or arrays on
   the stack where sizes are compile time constants. This removes the traffic (28 GiB
   in 13 steps) instead of making it cheaper. `muc/exahype` has tried scratch memory
   for ADER-DG. Not measured here.
3. **TwoPunctures** accounts for two thirds of all allocation calls of a run (some 22
   million, most of them tiny, setup only). Reusing its work arrays targets the setup
   time. Not measured.
4. **Many cores.** With 8 threads and 8 trees, 23 percent of the lock acquisitions
   find the lock taken, but threads wait for less than 2 percent of their time. On a
   node with many more cores, measure again; then separate locks per size and
   per-thread caches (prototyped, little gain on 8 cores) may pay off. Per-thread
   caches must never be destroyed before the static objects, which free memory at
   shutdown (a prototype ran into a double free this way).
5. **NUMA.** A recycled block stays on the memory of the socket which touched it
   first. On multi-socket nodes, free lists per NUMA domain may be needed. The test
   machine has one socket.
6. **Trim the pool.** Call `clear()` after the setup or after big mesh changes, or
   release blocks which have not been used for a while. Umpire's pools coalesce and
   release memory based on heuristics. A candidate if phases use different sizes.
7. **Variable sizes** (MPI exchange buffers, GPU batches): measure with several
   ranks. If the pool grows, round such requests up to size classes, or do not pool
   them.
8. **Huge pages** reduce the page faults a lot, but they have not paid off in run
   time. They may on machines where the TLB limits the kernels.
9. **Contiguous storage per data type** (`ChunkedMemoryPool` of
   `muc/exahype-memory-pool`) would give batched kernels contiguous data. It
   requires persistent slots of the grid entities.
10. **Statistics**: report `MemoryManager::toString()` at the end of a run.

## Consequences

- Everything which stems from `tarch::allocateMemory()` has to be released through
  `tarch::freeMemory()`, and vice versa. `std::free()` or `delete[]` on such data
  corrupts the heap. The manager reports pointers which it does not know as an error,
  which terminates the code, also in release builds.
- Before the pool, `tarch::freeMemory()` was `std::free()` and accepted data from
  `new[]`. The second-order interpolation of `toolbox::blockstructured` relied on
  this: it handed `new double[]` data to a `tarch::la::DynamicMatrix` which releases
  it through `tarch::freeMemory()`. The unit tests found it. A comparison of
  allocations and frees file by file does not find such a transfer of ownership.
  There may be further ones in code which no test runs.
- The manager does not return memory before someone calls `clear()`. Its footprint is
  the sum, over all sizes, of the maximum number of blocks of that size which have
  been in use at the same time. A code whose phases use different sizes holds the
  blocks of all phases.
- Codes with many different sizes, such as the exchange buffers of
  `STDVectorStackOverSmartPointers` in MPI runs, accumulate blocks of each size.
  This has not been measured. (The runs with AMR and SpreadOut use a single rank.)
- The singleton is never destroyed, as static objects free memory at shutdown.
- Recycled blocks hold old values, and memory checkers such as valgrind consider
  them initialised, i.e. they do not report reads before writes anymore. (Such a
  report has found a bug in the Finite Volume schemes, see
  `exahype2/api/fv/adrs/0003-roll-over-is-part-of-the-projection.md`.) Debug builds
  (`PeanoDebug>=1`) hence fill each block with NaN when they hand it out.
- A single lock protects the manager.
