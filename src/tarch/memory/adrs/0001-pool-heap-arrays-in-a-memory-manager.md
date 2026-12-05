# ADR 0001: Peano's data management draws from tarch::memory::MemoryManager

Status: accepted
Date: 2026-12-01

## Context

Peano codes allocate big arrays of a few sizes at a high rate: the data of cells and
faces which is not persistent. Compute kernels allocate temporaries on top. With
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
   subclass: `Recycle` (default of the managers) pools, `Native` maps directly onto
   (aligned) `new[]` and `delete[]`, or onto the OpenMP or SYCL routines. `free()`
   needs the mode too, so that a native block reaches the system without a look-up.
2. `tarch::allocateMemory()` and `tarch::freeMemory()` accept the `AllocationMode` as
   an optional last argument. Its default is `Native`: the routines then do exactly
   what they did before there was a pool (`std::aligned_alloc()` and `std::free()` in
   the host backend, whose files are unchanged). `Recycle` picks the pool and is
   limited to `MemoryLocation::Heap`.
3. Peano's data management passes `Recycle`. Compute kernels decide themselves how
   to handle their memory. The hand-written ones do not pass a mode, i.e. they keep
   their original behaviour. The host kernels which the DSLs (dslhype, dslhype2)
   generate pool their temporaries, see below.

### Who uses the pool

| allocation                                                          | pool                |
|---------------------------------------------------------------------|---------------------|
| arrays of cell and face data (the generated data classes, which the observers instantiate) | yes |
| host arrays of `exahype2::CellData` (observers create one per kernel call)                 | yes |
| exchange buffers of `STDVectorStackOverSmartPointers`                                     | yes |
| temporaries of the host kernels which dslhype and dslhype2 generate                       | yes                 |
| hand-written Riemann, reconstruction, interpolation and restriction kernels, `tarch::la`  | no, as before       |
| `exahype2::CopyCellDataGPU` and `CellDataFlattened`, particle memory pools                | no, as before |
| single objects, e.g. the tasks which observers create (they need constructors)             | no, as before |
| device data (`GPUMemoryManager`)                                    | its own pages       |

The observers do not allocate arrays themselves. In the single black hole, the
generated files which differ through this decision are the data classes in
`celldata/` and `facedata/`; the observers reach the pool through these classes and
through `exahype2::CellData`.

### Compute kernels

No pool is forced upon them, as the best choice depends on the task graph. The
generators of host kernels pick the pool: they emit `tarch::allocateMemory()` and
`tarch::freeMemory()` with `AllocationMode::Recycle`. Code for accelerators uses
`new[]`. We have decided this twice. What we know from the single black hole:

- The memory footprint does not change, although they account for the most bytes.
- With the task graph compilers of the time, this cost 2 to 3 percent of the run time
  of `fusion` and of the run with AMR and load balancing (23.86 to 24.38 s and 73.7
  to 76.1 s). Per-thread caches did not remove the cost in `fusion`.
- With a prototype of `assembly-concatenation-fusion` which needs one mesh sweep per
  Runge-Kutta stage (branch `peano-task-graph-optimisation`, one tree, 8 threads),
  `new[]` is the slower one: 0.567 against 0.456 s per time step (24 percent; another
  session has measured 0.505 against 0.416 s). One binary which switches between the
  `AllocationMode`s shows that the mode is the reason: `Recycle` 0.455 s, `Native`
  0.576 s. Both execute the same number of instructions, and the allocator's own code
  takes 0.3 of 10.7 additional CPU seconds. The memory-intensive functions wait
  longer for main memory: `Native` moves some 147 instead of 115 GB (VTune). That
  recycled blocks are still cached is our explanation, but we have not proven it.
- The decision above does not remove this gap. With the data management on the
  pool and the original kernels (`6ebf70b76` merged with `6420c50ae` of that
  branch), the setup takes 0.572 s per time step, against 0.573 s for the earlier
  program with `new[]` and 0.462 s for the one with pooled temporaries (5
  interleaved runs each). Its solution is bit-identical to the former.
- With generators which pass `AllocationMode::Recycle`, the setup takes 0.452 s per
  time step against 0.573 s with `new[]` (5 interleaved runs each; 0.461 s for the
  earlier program with pooled temporaries, whose solution is bit-identical). This is
  why the generators pool: we accept the cost with the older task graphs for it.
- With 8 trees, pooling remains faster, but gains less (see below). Another session
  has measured that short tasks get 3 to 6 times slower with pooled temporaries and 8
  trees, and has attributed much of it to the pool's lock. We have not measured single
  tasks; for the whole time step, the lock does not matter (see below).
- Compared with `new[]`, pooled temporaries change the last bits of the results,
  relative to max(1, value) by at most 7e-18 on the patches along the x-axis, and by
  at most 2.2e-16 on the whole final snapshot of the one-sweep setup. With
  `-ffp-model=precise -ffp-contract=off`, the former is bit-identical.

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

### Lock-free and per-thread designs

One binary of the one-sweep setup (see above, pooled kernel temporaries) with the host
pool switchable at start-up; time per step, 5 interleaved runs, and the median of the
differences to the single lock within each round:

| design                                                       | 1 tree          | 8 trees         |
|--------------------------------------------------------------|-----------------|-----------------|
| single lock (committed)                                      | 0.439           | 0.674           |
| one lock per block size, used blocks in 64 locked parts      | -0.4 percent    | +1.6 percent    |
| one lock-free stack per size (tagged head), block header     | -1.7 percent    | -1.9 percent    |
| one pool per thread, block header, blocks return to their owner through a lock-free stack | +38 percent | +8.5 percent |

- A second series with 8 trees only (10 rounds, the order of the variants shuffled in
  each round, 12 s apart; median of the per-round differences to the single lock,
  0.637 s per step; the committed code and the prototype of it differ by 0.1
  percent): locks per size +0.1 percent, lock-free stacks -0.6 percent (faster in 8 of
  10 rounds), and a cache of the blocks which a thread has just freed in front of the
  lock-free stacks (blocks per size and thread: 2, 4, 8) +1.3, +5.5 and +12.0 percent,
  slower in every round. Peak memory is the same (876 to 901 MiB). The probable reason
  is that a thread cache hides the freshest blocks from the thread which allocates next
  (it takes an older, uncached block), i.e. the best policy is one list from which all
  threads take the block which has been freed last. We have not measured the cache
  misses of the thread cache.
- The differences of the first two alternatives are not bigger than the noise (two
  nearly identical programs differed by 0.7 percent). All designs yield the same
  solution.
- The single lock is not what costs time: with 8 trees, 13 percent of 3.0 million
  lock acquisitions find it taken, and all threads together wait 0.43 s (at most
  0.06 s per thread) in a run of some 12 s with 8 threads.
- The pool per thread is slower as it recycles blocks later: a thread takes back the
  blocks which others have freed only once its own list is empty (probable reason).
  With one tree, it has 34 percent more last-level cache misses and moves some 144
  instead of 98 GB from and to main memory (VTune, one run each). With 8 trees, it
  needs 12 percent more memory.
- A design where each thread keeps what it frees is not an option without a limit:
  Peano often allocates on one thread and frees on another, i.e. the memory could
  grow without bounds (the "blowup" of the Hoard paper).
- The header based designs give up the detection of unknown pointers (but for a magic
  number) and the bookkeeping which GPUMemoryManager needs, as it cannot put headers
  into device memory. With the lock-free stack, clear() cannot release blocks while
  other threads allocate.

We keep the single lock. On nodes with many more threads, measure again; then the
locks per size are the first candidate, as they keep all checks.

### What costs time with 8 trees

With pooled temporaries, the setup takes 0.635 s per step with 8 trees and 0.418 s
with one tree (with `new[]` 0.717 and 0.514 s), i.e. pooling gains 11 instead of 19
percent of the time. Hardware profiles (VTune, one run each) show 20.5 s more CPU
time with 8 trees: 5.2 s in `memcpy`, mostly in copies which exist with one tree, too
(reconstruction of the patch with halo, roll over of the faces, projection), and
some 0.5 s in new merges of faces; slower compute kernels; 1.5 s in the OpenMP
runtime, of which the pool's lock is some 0.8 s of CPU time. The run moves some 146
instead of 98 GB from and to main memory with 66 percent more last-level cache
misses. Why is open; the allocator designs above do not change it.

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
2. **Memory handling of the generated kernels**, which is up to them: per-thread
   scratch memory sized once, one block for all temporaries of a kernel, arrays on the
   stack where sizes are compile time constants, or the pool as a generator option.
   `muc/exahype` has tried scratch memory for ADER-DG. Scratch memory has to remain
   safe if OpenMP switches tasks on a thread.
3. **TwoPunctures** accounts for two thirds of all allocation calls of a run (some 22
   million, most of them tiny, setup only). Reusing its work arrays targets the setup
   time. Not measured.
4. **Many cores.** On 8 threads, the lock does not matter (see above). On a node
   with many more cores, measure again. Per-thread caches must never be destroyed
   before the static objects, which free memory at shutdown (a prototype ran into a
   double free this way).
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

- A block has to be released with the `AllocationMode` of its allocation. Releasing
  pooled data through `std::free()`, `delete[]` or `tarch::freeMemory()` without
  `Recycle` is only detected once the system hands out the same address to the pool
  again. The reverse mistake (releasing other data with `Recycle`) is reported at once
  and terminates the code. Pooled arrays hence stay within the class which allocates
  them: the data classes, `exahype2::CellData` and the stack release their own arrays
  only.
- Two older mismatches remain in kernel code, which we leave as it was: the
  second-order interpolation hands `new double[]` data to a
  `tarch::la::DynamicMatrix`, which releases it through `tarch::freeMemory()`, and an
  ExaParty kernel benchmark releases data of `tarch::allocateMemory()` through
  `delete[]`. Both work with the system's allocator, which has to stay the one behind
  `Native` for as long as they exist.
- The manager does not return memory before someone calls `clear()`. Its footprint is
  the sum, over all sizes, of the maximum number of blocks of that size which have
  been in use at the same time. A code whose phases use different sizes holds the
  blocks of all phases.
- The sizes of the exchange buffers of `STDVectorStackOverSmartPointers` and of
  `exahype2::CellData` for several cells vary, and the pool keeps blocks of each size.
  This has not been measured with MPI, i.e. with several ranks the pool might grow.
- The singleton is never destroyed, as static objects free memory at shutdown.
- Recycled blocks hold old values, and memory checkers such as valgrind consider
  them initialised, i.e. they do not report reads before writes anymore. (Such a
  report has found a bug in the Finite Volume schemes, see
  `exahype2/api/fv/adrs/0003-roll-over-is-part-of-the-projection.md`.) Debug builds
  (`PeanoDebug>=1`) hence fill each block with NaN when they hand it out.
- A single lock protects the manager.
