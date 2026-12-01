# ADR 0002: Allocate arrays of plain data through the memory pool, not through new

Status: accepted
Date: 2026-12-01

## Context

`tarch::allocateMemory()` and `tarch::freeMemory()` serve main memory from
`tarch::memory::MemoryManager` (ADR 0001). The pool only helps with the data which
go through these routines. Every `new[]` bypasses it: Its blocks live in glibc's
arenas, between the free space which other allocations leave behind, and nothing in
Peano accounts for them.

## Decision

Arrays of plain data which a code allocates at runtime, i.e. outside of one-off setup
code, are allocated through `tarch::allocateMemory<T>(count,
tarch::MemoryLocation::Heap)` and released through `tarch::freeMemory(pointer,
tarch::MemoryLocation::Heap)` instead of `new T[count]` and `delete[]` (or `malloc()`
and `free()`). The rule holds for hand-written C++ and for the C++ which Python
generators emit.

The rule does not cover:

- Element types which need a constructor or destructor: `tarch::allocateMemory()`
  returns raw memory and `tarch::freeMemory()` calls no destructor.
- Single objects, which keep `new`, preferably behind a smart pointer.
- Standard containers.
- Arrays of a small size which is known at compile time: they belong on the stack
  (`std::array`, `tarch::la::Vector`).
- Memory which a third-party library allocates or releases.
- The temporaries of the kernels which the DSLs (dslhype, dslhype2) generate. A
  thread releases them itself, soon after it has allocated them, and pooling them
  costs run time without saving memory (ADR 0001).
- Device code, which cannot call the host's manager. Device memory comes from
  `tarch::accelerator::GPUMemoryManager`.

Code calls the two `tarch` routines rather than the `MemoryManager` singleton, as
they cover all memory locations and backends.

We apply the rule to new code and to code which we change for another reason. We do
not retrofit the existing `new[]`s in one go.

## Consequences

- A pointer has to be released by the counterpart of the routine which created it.
  Mixing `tarch::allocateMemory()` with `delete[]` or `std::free()` corrupts the
  heap. Smart pointers need a deleter which calls `tarch::freeMemory()`.
- Pooling is no goal in itself, as the generated kernels show (ADR 0001). The rule
  buys uniformity: the arrays are accounted for in one place, and the manager can be
  tuned without touching the allocating code. Where measurements show that the pool
  does not pay off, we record the exception here.
- The pool keeps blocks by their exact size. Arrays whose size changes from call to
  call let the pool grow (ADR 0001). Such code has to be checked before it follows
  the rule, e.g. with `MemoryManager::getAllocatedMemory()`.
