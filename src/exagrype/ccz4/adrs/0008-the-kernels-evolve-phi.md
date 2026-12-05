# ADR 0008: The kernels evolve phi with non-logarithmic gradients

Status: proposed
Date: 2026-11-30

## Context

Since the refactoring of the vacuum kernels (commit dc31bd36d, 2026-11-04), the source, the
non-conservative product and `maxEigenvalue()` of `exagrype::ccz4` were written for a family
of variables. Three local constants selected the member:

- `np`: the unknown Q[24] is `chi = phi^np`, i.e. the kernels computed `phi = pow(Q[24], 1/np)`
  and `chi = pow(phi, np)`.
- `CCZ4Sa`: the derivative of the lapse is `A_i = d_i alpha` (0) or `d_i ln alpha` (1).
- `CCZ4Sp`: the derivative of phi is `P_i = d_i phi` (0) or `d_i ln phi` (1).

From these followed the factors `Va`, `iVa`, `Vp` and `Riccihatfactor1/2` in many terms. The
constants were fixed at `np = 1`, `CCZ4Sa = 0` and `CCZ4Sp = 0`. Nothing could change them:
they were no parameters of the kernels, and everything around the kernels assumes these values.
The initial conditions set phi and its derivative, the constraint enforcement bounds phi, and
the derivative table of the second-order formulation (ADR 0005) defines `dLapse = d alpha` and
`P = d phi`.

The generality was unused, but it was paid for. Each call evaluated `pow()` twice and divided
by `np chi`, and it multiplied with factors which are one. It also evaluated a term of the
Ricci tensor whose factor `Riccihatfactor1` is zero. Whoever read the kernels had to evaluate
the switches by hand to see which equations they solve. The scalar-tensor kernel, which builds
on these kernels, is written with phi and non-logarithmic gradients.

## Decision

The kernels evolve phi itself, `phi = max(1e-2, Q[24])` as before, with the gradients
`P_i = d_i phi` and `A_i = d_i alpha`. The constants and the factors derived from them are
removed, and the expressions are simplified with their values:

| before | after |
| --- | --- |
| `pow(Q[24], 1/np)`, `chi` | `Q[24]`, `phi` |
| `Vp = 1/(np chi)`, `1/Vp` | `1/phi`, `phi` |
| `Va`, `iVa` | `1`, `alpha` |
| `Riccihatfactor1 P_i P_j` | dropped (the factor is zero) |
| `Riccihatfactor2` | `-2/phi^2` |
| `dtchi` | `dtphi` |

This holds for the source and the non-conservative product of both formulations and for
`maxEigenvalue()`.

## Consequences

- The kernels solve the same equations as before. Their results change at rounding level, as
  other expressions are evaluated. The rewrite came together with the one of ADR 0009, and
  both were validated together (see there).
- Whoever needs logarithmic variables, such as `ln alpha`, `ln phi` or `chi = phi^n`, writes a
  formulation of its own, with its initial conditions, constraint enforcement and derivative
  table, instead of a switch inside the kernels.
- The kernels do fewer operations. ADR 0009 gives the numbers of both rewrites.
