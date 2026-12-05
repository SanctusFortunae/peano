# ADR 0009: The kernels are written for few operations, measured by time

Status: proposed
Date: 2026-11-30

## Context

With the fourth-order Finite Differences, each grid cell and Runge-Kutta stage calls the
source once and the non-conservative product three times, once per normal. At commit
c0caa8d23 this cost 875 ns per grid point with the first-order formulation (Apple M2 Pro,
Apple clang 14, -O3, one thread). The kernels did much more than the equations need:

- The products of two Christoffel symbols in the Ricci tensor cost 1134 floating point
  operations, the array `DDup` (D with raised indices) 345.
- The second-order formulation evaluated terms which only the first-order formulation uses.
- Terms multiplied by `CCZ4s` were evaluated for `CCZ4s = 0`, i.e. in every run with a frozen
  shift such as the gauge wave. The same holds for the mu term with `CCZ4mu = 0`.
- The mu term recomputed the same contraction for each component, and the trace of the
  derivatives of B was computed several times.
- Up to seven divisions per call, some of them by constants such as 6.

The scalar-tensor kernel will add its terms to these kernels. They should first be as cheap as
possible in general relativity. Bit-wise identical results, which ADR 0001 required for its
cleanup, would forbid most of these rewrites, as a different order of operations rounds
differently.

## Decision

- **Rounding-level changes are accepted** for this rewrite. Instead of bit-wise identical
  results, it has to show that the results differ by rounding only (see the validation below).
- **The kernels skip what the switches make vanish.** Terms with `CCZ4s` are evaluated only for
  `CCZ4s != 0`, the mu term only for `CCZ4mu != 0`, and the derivative of `beta^k B_k^i` only
  for `CCZ4s = CCZ4b = 1`. The switches are 0 or 1 (ADR 0001). Terms which only the
  first-order formulation needs sit in `if constexpr`.
- **Cheaper contractions.** The products of two Christoffel symbols go through
  `X[a][b][c] = g^cm Gamma_abm` (about 400 instead of 1134 operations), and the terms with
  `DeltaGamma` and `P` through `g DeltaGamma`. `II_k = 2 alpha D_kij A^ij` contracts D with
  `A^ij` instead of building `DDup`. The mu term contracts `d_j D_mkl - d_m D_jkl` once, and the
  trace of the derivatives of B is computed once for D and P. One division by alpha per call,
  none by constants.
- **The curvature terms live once.** `src/exagrype/ccz4/CurvatureTerms.h` holds the Christoffel
  symbols and the two parts of the Ricci tensor (source and non-conservative product), so the
  scalar-tensor kernel can call the same formulas. `riccihatSourcePart()` takes Ghat and
  DeltaGamma as arguments, as the scalar-tensor kernel hands in other vectors.
- **The helpers are forced inline**, with `__attribute__((always_inline))` in front of the
  declaration and the implementation in the header. Without it, clang calls the two Ricci
  helpers out of line. tarch's `InlineMethod` is not used, as it is empty unless
  `UseManualInlining` is defined.
- **Time decides, not the count of operations.** A rewrite stays only if it makes the kernel
  faster. The equation of Ghat in the non-conservative product keeps the fused loop of
  c0caa8d23, although a variant with fewer operations exists (see the failed attempts).

## Failed attempts

- Ghat with the shared trace of the derivatives of B and the `CCZ4s` terms in a loop of
  their own: `ncpSecondOrder` became 3 to 8 % slower despite fewer operations (27 more stores,
  8 more loads in the release build). The same with the terms inside the loop: +13 %. Two
  versions of the fused loop behind `if (CCZ4s != 0)`: the first order was fastest, but the
  second order became 4 to 16 % slower. The kept variant branches on `CCZ4s` in the
  first-order formulation only.
- The helpers declared `inline` only: clang keeps the Ricci helpers out of line.
  `sourceSecondOrder` 121 instead of 101 ns, `ncpFirstOrder` 172 instead of 154 ns,
  `ncpSecondOrder` 89 ns, i.e. slower than before the rewrite (77 ns).
- Not done, as they save too little: the derivative of D as a matrix product (18 of 2357
  operations), and `g_ij` factored out of the equations of the metric and of `Aex` (a few tens).

## Consequences

| | c0caa8d23 | now |
| --- | --- | --- |
| `sourceFirstOrder`, operations (divisions) | 3540 (5) | 2357 (3) |
| `sourceSecondOrder` | 2915 (3) | 1647 (3) |
| `ncpFirstOrder` | 1736 (7) | 1373 (3) |
| `ncpSecondOrder` | 554 (3) | 512 (2) |
| `sourceFirstOrder`, ns per call | 281 | 163 (-42 %) |
| `sourceSecondOrder` | 247 | 105 (-57 %) |
| `ncpFirstOrder`, `CCZ4s` = 1 / 0 | 198 / 199 | 157 / 101 (-21 / -49 %) |
| `ncpSecondOrder`, `CCZ4s` = 1 / 0 | 80 / 82 | 78 / 79 (-2 / -4 %) |
| first order per grid point, `CCZ4s` = 1 / 0 | 874 / 876 | 635 / 464 (-27 / -47 %) |
| second order per grid point, `CCZ4s` = 1 | 482 | 337 (-30 %) |

Operations are counted in the assembly with all loops unrolled and both branches of each
switch, a fused multiply-add as two. The times are the minimum over seven rounds on 4096
random states, both versions in one process. `benchmarks/exagrype/ccz4-kernel-timing`
measures the current kernels in the same way. A whole run of the gauge wave (rk4fd4, 27^3,
t = 1.0, frozen shift, one thread, minimum CPU time of three alternating runs) takes 26 %
less time with the first order (42.7 to 31.4 s) and 7 % less with the second order
(48.3 to 44.8 s), whose reconstruction and compact stencils cost the same as before.

- The results of all CCZ4 runs change at rounding level.
- `CurvatureTerms.h` implements its routines in the header, against the convention that
  headers only declare, and it uses a GNU attribute, which GCC and clang accept.
- Whoever changes a kernel measures the time, too. Fewer operations alone are no argument.
- The non-conservative product still evaluates the derivative terms of all three axes,
  although the scheme hands over the derivative along `normal` only, i.e. most of its
  products multiply zeros. Computing the column of `normal` only is being addressed
  separately and is not part of this rewrite.

## How the change was validated

- A harness compiles the kernels of c0caa8d23 into a namespace of their own, next to the new
  ones, as in ADR 0001. It compares them on random states for all combinations of the
  slicing (3), `CCZ4c`, `CCZ4b` and `CCZ4s` (2 each), with `CCZ4mu = 0` in a quarter of the
  samples: 120000 states per source, 360000 calls per non-conservative product (all
  normals). The relative difference of an entry is its largest absolute difference divided
  by the largest magnitude of the old value.
  - Non-conservative product, primary entries: bit-wise identical, both formulations.
    Secondary entries: 3 of 33 bit-wise identical, the others within 3.9e-16.
  - Source, first order: 7 of 25 primary entries bit-wise identical, all within 5.1e-16;
    secondary entries within 3.9e-16. Second order: 16 of 25 bit-wise identical, all within
    5.1e-16. Some entries differ in the sign of zero only.
  - `maxEigenvalue()`: bit-wise identical.
- Gauge wave, 27^3, t = 0.1: the errors of the lapse are unchanged in all ten printed digits
  (rk4fd4 first order 2.7134185860e-06, second order 5.9653731765e-07, fv 6.5884531401e-03).
  The last snapshots differ by at most 1.1e-16, for states of magnitude 1.07.
- Gauge wave, 81^3: the errors of the lapse are unchanged in all ten digits (rk4fd4 first
  and second order, fv). The last snapshots of the first order and of fv differ by at most
  6.1e-16, those of the second order by 2.3e-13, in Kex and Theta. This is the sensitivity
  of the second-order formulation to rounding, not a change: the kernels of c0caa8d23,
  rebuilt with -ffp-contract=off (same code, other rounding), differ from themselves by
  4.5e-13 in the same entries (2.9e-14 at 27^3). The compact second derivatives of the
  reconstructed derivatives pass noise on the scale of the grid on (rkfd4 ADR 0003).
- The convergence study of the gauge wave (fv, rk1fd4 to rk4fd4, both formulations,
  h = 1/9, 1/27, 1/81, by hand, as convergence-study.py needs /proc) reaches all expected
  orders. The first-order errors equal the reference table of gauge-wave.py in all printed
  digits.
- Single black hole (integration-study.py with fv and rk4fd4, AMR 0 and 1, sequential, one
  tree): both versions pass, and their last snapshots differ by at most 2.2e-16 on the same
  mesh.
- The C++ unit tests (`FlatSpacetimeTest`, `GammaDriverTest`, release and asserts) and the
  Python unit tests pass.
