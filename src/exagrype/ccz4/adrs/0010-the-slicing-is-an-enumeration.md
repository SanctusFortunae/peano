# ADR 0010: The slicing condition is an enumeration

Status: proposed
Date: 2026-11-30

## Context

The parameter `CCZ4LapseType` selects the slicing condition
`d_t alpha = -alpha^2 g(alpha) (K - 2 c Theta)`. It was an integer. The kernels took 0 as
harmonic slicing (g = 1), 1 as 1+log slicing (g = 2/alpha), and any other value as a frozen
lapse (g = 0). The Python solvers listed it among the switches
(`CCZ4SolverBase.Switches`), which accept 0 and 1 only, i.e. the frozen lapse could not be
selected.

The scalar-tensor work needs the frozen lapse: cosmological runs in the synchronous gauge
keep alpha = 1. Allowing a third integer would have fixed that, but a script with
`CCZ4LapseType=1` still does not say which slicing it uses, and the meaning of each integer
lived in three places: the kernels, the Python check and the documentation.

## Decision

- C++: `exagrype::ccz4::LapseType` is an `enum class` with the members `Harmonic`,
  `OnePlusLog` and `Frozen`. The kernels take it instead of an integer and select g with a
  `switch` over the members. `Kernels.h` documents the equation for each member.
- Python: `CCZ4SolverBase.LapseType` is an `enum.Enum` with the same names. The parameter keeps
  its key `CCZ4LapseType`, defaults to `LapseType.Harmonic` and accepts the members only.
  Integers, strings and anything else raise a `TypeError` which lists the members.
- The solver emits the member as a constant of the C++ enumeration,
  `static constexpr ::exagrype::ccz4::LapseType CCZ4LapseType = ::exagrype::ccz4::LapseType::OnePlusLog;`.
  For this, the generated header of the solver includes `exagrype/ccz4/Kernels.h`, through
  the new `exahype2.api.Solver.add_abstract_solver_header_include()`. The includes of
  `add_user_solver_includes()` reach the implementation file only.
- `CCZ4b` and `CCZ4s` remain integer switches (0 or 1, ADR 0001). They are on/off switches
  of terms, and the kernels multiply with them.

## Consequences

- Scripts which pass an integer fail with a `TypeError` and have to name the member, e.g.
  `CCZ4LapseType=exagrype.api.FOCCZ4Solver.LapseType.OnePlusLog`. The scripts, tests and
  tutorials of the repository do so.
- The names of the Python members have to equal those of the C++ members, as the solver
  emits the C++ name from the Python name. A unit test compares both lists with `Kernels.h`.
- Solvers which do not call `add_abstract_solver_header_include()` get the same header as
  before, apart from one line of blanks which is now empty.
- The kernels compute the same values as before for harmonic and 1+log slicing. The frozen
  lapse now has a name, and the Python solvers accept it.

## How the change was validated

- The harness of ADR 0009 maps the integers of the kernels of c0caa8d23 onto the members:
  its output is byte-identical to the one before the change, for all switch combinations.
- Gauge wave (27^3, t = 0.1, fv and rk4fd4, first and second order): the snapshots are
  bit-wise identical to the ones before the change.
- Python unit tests: the members match `Kernels.h`, the emitted constant for each member,
  the rejection of integers and other values, and the include in the generated header.
  The C++ unit tests pass.
