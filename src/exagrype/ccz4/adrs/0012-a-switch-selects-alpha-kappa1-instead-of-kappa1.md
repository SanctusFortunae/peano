# ADR 0012: A switch selects alpha kappa1 instead of kappa1

Status: proposed
Date: 2026-12-02

## Context

The damping coefficient kappa1 damps Theta, the trace K and Ghat, and through Ghat the vector
b of the Gamma driver. The literature writes these terms in two ways:

- **alpha kappa1, the covariant form.** Alic et al. 2012 (arXiv:1106.2254, Eqs. 17-19),
  Dumbser et al. 2018 (arXiv:1707.09910, Eqs. 12f-h) and the ExaGRyPE paper
  (arXiv:2406.11626, Eqs. 56-58) print it.
- **kappa1, the rescaled form.** Alic, Kastaun and Rezzolla 2013 (arXiv:1307.7391,
  Sec. III F, Eq. 27) replace kappa1 by kappa1/alpha.
  - Reason: singularity-avoiding slicings drive the lapse to zero, which switches the damping
    off exactly where the violations are largest.
  - Effect: with kappa3 = 1, black holes develop an exponentially growing mode with the
    covariant form, and none with the rescaled one.
  - Cost: the damping terms are only spatially covariant.
- Radia et al. 2021 (arXiv:2112.10567) print alpha kappa1 but use kappa1 in their code
  (footnote 7), as it "allows stable evolution of BHs with kappa3=1".

The kernels of `exagrype::ccz4` used kappa1 without the lapse, with the comment "k1 is already
lapse-rescaled". The ExaGRyPE paper does not mention this. A setup with a lapse other than
one could hence not reproduce the equations the papers print, e.g. the cosmological runs of
the scalar-tensor work in harmonic slicing.

## Decision

- The integer switch `CCZ4k1Rescaled` selects the form. 1 takes kappa1 as it is. 0
  multiplies kappa1 with the lapse (alpha kappa1).
  - The kernels compute the coefficient once and use it in the three equations.
  - With 1, they perform the same operations as before.
- **The default is 1, i.e. what the code did before.** No existing run changes, including
  black hole scripts outside the repository which do not know the switch. Setups which need
  the equations of the papers set 0.
- The black hole setups of the repository set 1 explicitly, to state the choice:
  - `benchmarks/exagrype/single-black-hole/single-black-hole.py`;
  - tutorials 522 and 523 and their illustration scripts.
- `CCZ4k1Rescaled` is a switch like `CCZ4b` and `CCZ4s` (ADR 0001): an integer, 0 or 1.
- The scalar-tensor kernel will follow the same switch in its fourth damped equation (K_Phi).

### First version of this decision

The first version (2026-12-02, PR #140, `fddc762dd`) made 0, the form of the papers, the
default. It was changed to 1 the same day: every black hole script outside the repository
would then have run with alpha kappa1 without noticing. Such a run does not fail. With the
default kappa3 = 0.5 the covariant form is stable (Alic et al. 2012), but the damping near
the puncture changes, and the results no longer match the former ones.

## Consequences

- **Nothing changes by default.** Runs which do not set the switch behave as before.
- **The equations of the papers need 0.** Scripts which compare with the printed equations,
  such as cosmological runs in harmonic slicing, have to set it.
- **Effect of 0 on the gauge wave** (lapse between 0.95 and 1.05): too small to show up in the
  reference table of gauge-wave.py (see the validation below).

## How the change was validated

- With `CCZ4k1Rescaled=1`, the harness of ADR 0009 yields output which is byte-identical to the
  one before the change, for all switch combinations.
- `exagrype::ccz4::tests::ConstraintDampingTest` evaluates the source for kappa1 and for zero,
  on a perturbed spacetime with a lapse of 0.6. It checks two things:
  - with 1, kappa1 changes the right-hand sides of Theta, Ghat, b and K, and nothing else;
  - with 0, it changes them by exactly alpha times as much, in both formulations.

  A kernel which ignores the switch fails the test.
- Python unit tests: the default, the emitted constant, and the rejection of values other
  than 0 and 1.
- Single black hole (integration-study.py with fv and rk4fd4, AMR 0 and 1, sequential, one
  tree), which sets 1: the last snapshots are bit-wise identical to the ones before the
  change.
- Gauge wave with the default 1: the last snapshots (27^3, fv and rk4fd4, first and second
  order) are bit-wise identical to the ones before the change.
- Gauge wave convergence study with 0 (fv, rk1fd4 to rk4fd4, both formulations, h = 1/9,
  1/27, 1/81):
  - The errors of the lapse change by at most 4e-5 (first order) and 6.2e-4 (second
    order) relative to the ones with kappa1.
  - The reference table of gauge-wave.py (first order, three digits) and all orders (two
    decimals) are unchanged, and all schemes reach their expected orders.
- `benchmarks/exagrype/fo_vs_so` with 0: both tables on top of fo_vs_so.py (differences per
  unknown at 27^3, errors at 27^3 and 81^3) are unchanged in their two printed digits.
- The scalar-field gauge wave (rk4fd4, inner additive coupling) runs to its end time with 0.
