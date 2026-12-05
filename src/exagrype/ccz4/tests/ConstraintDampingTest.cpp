// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "ConstraintDampingTest.h"

#include "exagrype/ccz4/Kernels.h"
#include "exagrype/initialvalues/InitialValues.h"
#include "tarch/tests/TestMacros.h"

#include <cmath>


namespace {
  constexpr int Unknowns = 58;
  constexpr int Primary  = 25;

  constexpr int Theta   = 12;
  constexpr int Ghat    = 13;
  constexpr int Lapse   = 16;
  constexpr int VectorB = 20;
  constexpr int Trace   = 23;

  constexpr exagrype::ccz4::LapseType CCZ4LapseType = exagrype::ccz4::
    LapseType::OnePlusLog;
  constexpr double CCZ4c    = 1.0;
  constexpr double CCZ4e    = 1.0;
  constexpr double CCZ4f    = 0.75;
  constexpr int    CCZ4b    = 1;
  constexpr int    CCZ4s    = 1;
  constexpr double CCZ4itau = 1.0;
  constexpr double CCZ4eta  = 1.0;
  constexpr double CCZ4k1   = 0.1;
  constexpr double CCZ4k2   = 0.3;
  constexpr double CCZ4k3   = 0.5;

  constexpr double Tolerance = 1e-12;

  /**
   * Flat spacetime plus a reproducible perturbation of all entries, so
   * Theta, Ghat and the derivatives of the metric differ from zero and the
   * lapse from one
   */
  void initPerturbedSpacetime(double* Q) {
    exagrype::initialvalues::
      flat(Q, tarch::la::Vector<Dimensions, double>(0.0), 0.0);
    unsigned int state = 20261202u;
    auto         noise = [&state]() {
      state = 1664525u * state + 1013904223u;
      return 0.4 * (state / 4294967296.0) - 0.2;
    };
    for (int i = 0; i < Unknowns; i++) {
      Q[i] += noise();
    }
    Q[Lapse] = 0.6;
  }

  /**
   * Theta, Ghat and K, and b, as the Gamma driver (CCZ4s=1) adds the time
   * derivative of Ghat to the one of b
   */
  bool isDamped(int entry) {
    return entry == Theta or (entry >= Ghat and entry < Ghat + 3)
           or (entry >= VectorB and entry < VectorB + 3) or entry == Trace;
  }

  /** Source of both formulations, the second-order one behind the first */
  void source(
    const double* Q,
    double        kappa1,
    int           rescaled,
    double*       S,
    double*       SSO
  ) {
    exagrype::ccz4::sourceFirstOrder(
      S,
      S + Primary,
      Q,
      Q + Primary,
      CCZ4LapseType,
      CCZ4c,
      CCZ4e,
      CCZ4f,
      CCZ4b,
      CCZ4s,
      CCZ4itau,
      CCZ4eta,
      kappa1,
      rescaled,
      CCZ4k2,
      CCZ4k3
    );
    exagrype::ccz4::sourceSecondOrder(
      SSO,
      Q,
      Q + Primary,
      CCZ4LapseType,
      CCZ4c,
      CCZ4e,
      CCZ4f,
      CCZ4b,
      CCZ4s,
      CCZ4itau,
      CCZ4eta,
      kappa1,
      rescaled,
      CCZ4k2,
      CCZ4k3
    );
  }
} // namespace


exagrype::ccz4::tests::ConstraintDampingTest::ConstraintDampingTest():
  TestCase("exagrype::ccz4::tests::ConstraintDampingTest") {}


void exagrype::ccz4::tests::ConstraintDampingTest::run() {
  testMethod(testOnlyThetaTraceAndGhatAreDamped);
  testMethod(testLapseFactor);
}


void exagrype::ccz4::tests::ConstraintDampingTest::
  testOnlyThetaTraceAndGhatAreDamped() {
  double Q[Unknowns];
  initPerturbedSpacetime(Q);

  double damped[Unknowns], dampedSO[Primary];
  double undamped[Unknowns], undampedSO[Primary];
  source(Q, CCZ4k1, 1, damped, dampedSO);
  source(Q, 0.0, 1, undamped, undampedSO);

  for (int i = 0; i < Unknowns; i++) {
    if (isDamped(i)) {
      validateWithParams1(std::abs(damped[i] - undamped[i]) > Tolerance, i);
    } else {
      validateNumericalEqualsWithParams1(damped[i], undamped[i], i);
    }
  }
  for (int i = 0; i < Primary; i++) {
    if (isDamped(i)) {
      validateWithParams1(std::abs(dampedSO[i] - undampedSO[i]) > Tolerance, i);
    } else {
      validateNumericalEqualsWithParams1(dampedSO[i], undampedSO[i], i);
    }
  }
}


void exagrype::ccz4::tests::ConstraintDampingTest::testLapseFactor() {
  double Q[Unknowns];
  initPerturbedSpacetime(Q);
  const double alpha = Q[Lapse];

  double rescaled[Unknowns], rescaledSO[Primary];
  double rescaledUndamped[Unknowns], rescaledUndampedSO[Primary];
  double covariant[Unknowns], covariantSO[Primary];
  double covariantUndamped[Unknowns], covariantUndampedSO[Primary];
  source(Q, CCZ4k1, 1, rescaled, rescaledSO);
  source(Q, 0.0, 1, rescaledUndamped, rescaledUndampedSO);
  source(Q, CCZ4k1, 0, covariant, covariantSO);
  source(Q, 0.0, 0, covariantUndamped, covariantUndampedSO);

  for (int i = 0; i < Unknowns; i++) {
    validateNumericalEqualsWithEpsWithParams1(
      covariantUndamped[i],
      rescaledUndamped[i],
      Tolerance,
      i
    );
    validateNumericalEqualsWithEpsWithParams1(
      covariant[i] - covariantUndamped[i],
      alpha * (rescaled[i] - rescaledUndamped[i]),
      Tolerance,
      i
    );
  }
  for (int i = 0; i < Primary; i++) {
    validateNumericalEqualsWithEpsWithParams1(
      covariantSO[i] - covariantUndampedSO[i],
      alpha * (rescaledSO[i] - rescaledUndampedSO[i]),
      Tolerance,
      i
    );
  }
}
