# ADR 0011: The solver registers its kernel terms when it is realised

Status: proposed
Date: 2026-12-01

## Context

`CCZ4SolverBase` registered the source and the maximum eigenvalue at the end of its
constructor. To build them, it called the hooks `_source_implementation()` and
`_max_eigenvalue_implementation()` of the subclass, before the constructor of the subclass
had run any further. Since ADR 0003, the non-conservative product is registered later, when
the solver is realised, as it depends on the numerical scheme.

A hook which reads an attribute of the subclass fails in the constructor of the base class.
`FOSOCCZ4Solver` ran into this when its source started to take the names of its arguments
from its auxiliary variables: the set did not exist yet, and it had to be created in front of
the constructor of the base class. The scalar-tensor solver will run into it again, as its
source and its non-conservative product read the model of the scalar field, which its own
constructor sets.

## Decision

- The constructor registers no kernel term. `generate_solver_realisation()` registers the
  source, the maximum eigenvalue and the non-conservative product
  (`CCZ4SolverBase._register_kernel_terms()`), before it hands over to the base class. The
  hooks run at this point, i.e. after the constructors of all subclasses.
- All three terms follow the rules of the non-conservative product of ADR 0003
  (`_register_kernel_term()`): they are stateless, a realisation replaces the terms of a
  former one, and a term of the same name added with `add_pde_term()` is rejected with a
  `ValueError`. Whoever needs another term derives a solver class and overrides its hook.
- The initial condition is still registered in the constructor (`FOSOCCZ4Solver`) or by the
  user. It is no kernel term of CCZ4.

## Consequences

- Before the realisation, a CCZ4 solver has no source, no maximum eigenvalue and no
  non-conservative product. Code which reads them in between calls the hooks, or realises the
  solver first. Within the repository, only unit tests did so.
- Code which lets a numerical scheme construct its tasks without the realisation of the solver
  (`scheme.construct_output()` in unit tests) has to call `_register_kernel_terms()` first.
  Otherwise the scheme sees no maximum eigenvalue, and adaptive time stepping fails.
- `FOSOCCZ4Solver` creates its auxiliary variables after the constructor of the base class
  again.
- A source added with `add_pde_term()` used to replace the one of the solver silently. It now
  fails when the solver is realised.
- The generated solver class lists the initial condition first, as it is registered first. The
  code of each term is the same.

## How the change was validated

- Gauge wave (27^3, t = 0.1, fv and rk4fd4, first and second order): the snapshots are
  bit-wise identical to the ones before the change. The generated sources are byte-identical
  apart from `AbstractCCZ4.h` and `AbstractCCZ4.cpp`, which hold the same lines in another
  order, and the build directory in `Constants.h`.
- The scalar-field gauge wave (rk4fd4, inner additive coupling), whose generator realises the
  solvers through their own `generate_solver_realisation()`: snapshots identical to the ones
  before the change.
- Python unit tests: no kernel term before the realisation; each term once and stateless
  after it, also after a second realisation; the rejection of all three terms added with
  `add_pde_term()`, stateless or not.
