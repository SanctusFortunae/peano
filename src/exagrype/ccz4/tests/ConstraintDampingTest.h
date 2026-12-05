// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"


namespace exagrype {
  namespace ccz4 {
    namespace tests {
      class ConstraintDampingTest;
    } // namespace tests
  } // namespace ccz4
} // namespace exagrype


/**
 * Checks of the damping coefficient kappa1 and of its switch CCZ4k1Rescaled
 *
 * kappa1 damps Theta, the trace K and Ghat in the source (see
 * exagrype::ccz4::sourceFirstOrder()). With CCZ4k1Rescaled=1, the kernels
 * use kappa1 as it is. With 0, they multiply it with the lapse. The terms
 * are linear in kappa1, so the test needs no formula of its own: it
 * evaluates the source for kappa1 and for zero on a perturbed flat spacetime
 * with a lapse other than one and checks that
 *
 * - with CCZ4k1Rescaled=1, kappa1 changes the right-hand sides of Theta, K and
 *   Ghat, and of b, whose equation holds the time derivative of Ghat (Gamma
 *   driver), and nothing else;
 * - with CCZ4k1Rescaled=0, it changes them by exactly alpha times as much,
 *   in both formulations, and without kappa1 both variants agree.
 *
 * The rationale is written down in
 * src/exagrype/ccz4/adrs/0012-a-switch-selects-alpha-kappa1-instead-of-kappa1.md.
 */
class exagrype::ccz4::tests::ConstraintDampingTest:
  public tarch::tests::TestCase {
private:
  void testOnlyThetaTraceAndGhatAreDamped();
  void testLapseFactor();

public:
  ConstraintDampingTest();

  virtual void run() override;
};
