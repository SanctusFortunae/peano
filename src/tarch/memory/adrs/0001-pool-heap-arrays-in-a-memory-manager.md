# ADR 0001: Pool the heap arrays in tarch::memory::MemoryManager

Status: accepted (tuning in progress)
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

1. `tarch::memory::MemoryManager` recycles blocks of main memory. It has the syntax of
   `tarch::accelerator::GPUMemoryManager`, which becomes its subclass. The base class
   holds the bookkeeping, a subclass only overrides `acquirePage()` and
   `releasePage()`.
2. `tarch::allocateMemory()` and `tarch::freeMemory()` serve
   `MemoryLocation::Heap` from the manager.

### How the expensive allocations use the manager

| allocation                                   | how                                                                 |
|----------------------------------------------|---------------------------------------------------------------------|
| arrays of cell and face data (generated)     | already call `tarch::allocateMemory()`, no change                   |
| temporaries of host kernels (dslhype, dslhype2) | the generators emit `tarch::allocateMemory()` instead of `new[]` |
| temporaries of FV and MUSCL-Hancock Riemann loops, I&R kernels | already call `tarch::allocateMemory()` |
| device data (GPUMemoryManager)               | inherits the bookkeeping                                            |

Not moved: small objects (grid traversal events, MPI requests, control blocks of smart
pointers), which glibc serves well, and the initial data of TwoPunctures, which is
setup code. Accelerator kernels keep their allocation.

### Alternatives

- `MALLOC_ARENA_MAX`: does not help all codes and it is outside of the code.
- Another allocator (jemalloc, tcmalloc, mimalloc, tbbmalloc): a further dependency.
  The branch `muc/exahype-optimised-spacetree` offers mimalloc as a CMake option.
- One contiguous buffer per data type with a slot per grid entity
  (`muc/exahype-memory-pool`, `tarch::accelerator::ChunkedMemoryPool`): gives
  contiguous data for batched kernels, but it requires grid entities with persistent
  slots, which that branch's grid engine has and Peano's stacks do not have.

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
- With pooled kernel temporaries, the compiler contracts the floating-point
  operations of a kernel differently (inferred): the final snapshot of the single black
  hole changes by at most 7e-18 relative to max(1, value). With
  `-ffp-model=precise -ffp-contract=off`, it is bit-identical. The pool without the
  kernel change reproduces the previous results bit by bit.
- The manager does not return memory before someone calls `clear()`. Its footprint is
  the sum, over all sizes, of the maximum number of blocks of that size which have
  been in use at the same time. A code whose phases use different sizes holds the
  blocks of all phases.
- Codes with many different sizes, such as the exchange buffers of
  `STDVectorStackOverSmartPointers` in MPI runs, accumulate blocks of each size.
  This has not been measured.
- The singleton is never destroyed, as static objects free memory at shutdown.
- Recycled blocks hold old values, and memory checkers such as valgrind consider
  them initialised, i.e. they do not report reads before writes anymore. (Such a
  report has found a bug in the Finite Volume schemes, see
  `exahype2/api/fv/adrs/0003-roll-over-is-part-of-the-projection.md`.) Debug builds
  (`PeanoDebug>=1`) hence fill each block with NaN when they hand it out.
- A single lock protects the manager.
