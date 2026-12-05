// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
//
// Time per call of the pointwise CCZ4 kernels of exagrype::ccz4, see
// README.dox.
#include "exagrype/ccz4/Kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>


namespace {
  using exagrype::ccz4::LapseType;

  constexpr int Unknowns           = 25;
  constexpr int AuxiliaryVariables = 33;
  constexpr int Rounds             = 7;

  // Parameters of the black hole setups. CCZ4s is varied: the gauge wave runs
  // with a frozen shift (0), the black holes with the Gamma driver (1).
  constexpr LapseType CCZ4LapseType  = LapseType::OnePlusLog;
  constexpr double    CCZ4c          = 1.0;
  constexpr double    CCZ4e          = 1.0;
  constexpr double    CCZ4f          = 0.75;
  constexpr int       CCZ4b          = 1;
  constexpr double    CCZ4itau       = 1.0;
  constexpr double    CCZ4eta        = 1.0;
  constexpr double    CCZ4k1         = 0.1;
  constexpr int       CCZ4k1Rescaled = 1;
  constexpr double    CCZ4k2         = 0.0;
  constexpr double    CCZ4k3         = 0.5;
  constexpr double    CCZ4mu         = 0.2;
  constexpr double    CCZ4GLMc       = 1.2;
  constexpr double    CCZ4GLMd       = 2.0;

  struct States {
    std::vector<double> Q, Qaux, gradQ, gradQaux;

    // A conformal metric close to the identity, lapse and phi close to one,
    // all other entries and the derivatives small
    explicit States(int n):
      Q(n * Unknowns),
      Qaux(n * AuxiliaryVariables),
      gradQ(n * Unknowns),
      gradQaux(n * AuxiliaryVariables) {
      std::mt19937_64                        generator(1);
      std::uniform_real_distribution<double> random(-1.0, 1.0);
      for (int p = 0; p < n; p++) {
        double* q = &Q[p * Unknowns];
        for (int i = 0; i < Unknowns; i++) {
          q[i] = 0.1 * random(generator);
        }
        q[0] += 1.0;
        q[3] += 1.0;
        q[5] += 1.0;
        q[16] += 1.0;
        q[24] += 1.0;
      }
      for (double& x : Qaux) {
        x = 0.1 * random(generator);
      }
      for (double& x : gradQ) {
        x = 0.1 * random(generator);
      }
      for (double& x : gradQaux) {
        x = 0.1 * random(generator);
      }
    }
  };

  // Minimum over the rounds of the time per call in ns. call(p, r) evaluates
  // the kernel for state p in repetition r and returns a value of the output,
  // which is accumulated so the compiler cannot drop the call.
  template <class Call>
  double nanosecondsPerCall(
    int     states,
    int     repetitions,
    Call    call,
    double& sink
  ) {
    double result = 1e300;
    for (int round = 0; round < Rounds; round++) {
      const auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < repetitions; r++) {
        for (int p = 0; p < states; p++) {
          sink += call(p, r);
        }
      }
      const auto end = std::chrono::steady_clock::now();
      result         = std::min(
        result,
        std::chrono::duration<double, std::nano>(end - start).count()
          / (double(states) * repetitions)
      );
    }
    return result;
  }
} // namespace


int main(int argc, char** argv) {
  const int states      = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int repetitions = argc > 2 ? std::atoi(argv[2]) : 50;

  const States data(states);
  double       S[Unknowns];
  double       Saux[AuxiliaryVariables];
  double       B[Unknowns];
  double       Baux[AuxiliaryVariables];
  double       sink = 0.0;

  auto Q        = [&](int p) { return &data.Q[p * Unknowns]; };
  auto Qaux     = [&](int p) { return &data.Qaux[p * AuxiliaryVariables]; };
  auto gradQ    = [&](int p) { return &data.gradQ[p * Unknowns]; };
  auto gradQaux = [&](int p) { return &data.gradQaux[p * AuxiliaryVariables]; };

  std::printf("%-18s %6s %12s\n", "kernel", "CCZ4s", "ns per call");
  for (int CCZ4s = 0; CCZ4s <= 1; CCZ4s++) {
    const double sourceFO = nanosecondsPerCall(
      states,
      repetitions,
      [&](int p, int) {
        exagrype::ccz4::sourceFirstOrder(
          S,
          Saux,
          Q(p),
          Qaux(p),
          CCZ4LapseType,
          CCZ4c,
          CCZ4e,
          CCZ4f,
          CCZ4b,
          CCZ4s,
          CCZ4itau,
          CCZ4eta,
          CCZ4k1,
          CCZ4k1Rescaled,
          CCZ4k2,
          CCZ4k3
        );
        return S[7] + Saux[20];
      },
      sink
    );
    const double sourceSO = nanosecondsPerCall(
      states,
      repetitions,
      [&](int p, int) {
        exagrype::ccz4::sourceSecondOrder(
          S,
          Q(p),
          Qaux(p),
          CCZ4LapseType,
          CCZ4c,
          CCZ4e,
          CCZ4f,
          CCZ4b,
          CCZ4s,
          CCZ4itau,
          CCZ4eta,
          CCZ4k1,
          CCZ4k1Rescaled,
          CCZ4k2,
          CCZ4k3
        );
        return S[7];
      },
      sink
    );
    // The schemes call the non-conservative product once per normal
    const double ncpFO = nanosecondsPerCall(
      states,
      repetitions,
      [&](int p, int r) {
        exagrype::ccz4::ncpFirstOrder(
          B,
          Baux,
          Q(p),
          Qaux(p),
          gradQ(p),
          gradQaux(p),
          (p + r) % 3,
          CCZ4LapseType,
          CCZ4c,
          CCZ4e,
          CCZ4f,
          CCZ4b,
          CCZ4s,
          CCZ4mu
        );
        return B[7] + Baux[20];
      },
      sink
    );
    const double ncpSO = nanosecondsPerCall(
      states,
      repetitions,
      [&](int p, int r) {
        exagrype::ccz4::ncpSecondOrder(
          B,
          Q(p),
          Qaux(p),
          gradQ(p),
          gradQaux(p),
          (p + r) % 3,
          CCZ4LapseType,
          CCZ4c,
          CCZ4e,
          CCZ4f,
          CCZ4b,
          CCZ4s,
          CCZ4mu
        );
        return B[7];
      },
      sink
    );

    std::printf("%-18s %6d %12.1f\n", "sourceFirstOrder", CCZ4s, sourceFO);
    std::printf("%-18s %6d %12.1f\n", "sourceSecondOrder", CCZ4s, sourceSO);
    std::printf("%-18s %6d %12.1f\n", "ncpFirstOrder", CCZ4s, ncpFO);
    std::printf("%-18s %6d %12.1f\n", "ncpSecondOrder", CCZ4s, ncpSO);
    std::printf(
      "%-18s %6d %12.1f\n",
      "FO per grid point",
      CCZ4s,
      sourceFO + 3.0 * ncpFO
    );
    std::printf(
      "%-18s %6d %12.1f\n",
      "SO per grid point",
      CCZ4s,
      sourceSO + 3.0 * ncpSO
    );
  }

  const double eigenvalue = nanosecondsPerCall(
    states,
    repetitions,
    [&](int p, int r) {
      double lambda;
      exagrype::ccz4::
        maxEigenvalue(Q(p), (p + r) % 3, CCZ4e, CCZ4GLMc, CCZ4GLMd, &lambda);
      return lambda;
    },
    sink
  );
  std::printf("%-18s %6s %12.1f\n", "maxEigenvalue", "-", eigenvalue);

  // Printed so the compiler has to evaluate every call
  std::printf("(checksum %g)\n", sink);
  return EXIT_SUCCESS;
}
