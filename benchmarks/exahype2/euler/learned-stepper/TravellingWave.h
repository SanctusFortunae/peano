// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

namespace benchmarks::exahype2::euler::learned_stepper {
  /**
   * Density wave which travels with constant velocity and pressure
   *
   * This is an exact solution of the Euler equations. Without any environment
   * variable, it is the entropy wave of the smooth convergence test. The
   * variables are read once, i.e. one executable can simulate many waves:
   *
   * - WAVE_AMPLITUDE (0.2)
   * - WAVE_NUMBER (1): Periods per domain width.
   * - WAVE_ANGLE (0): Direction of the wave and of its velocity in degrees.
   * - WAVE_SPEED (1)
   * - WAVE_PRESSURE (1)
   * - WAVE_NOISE (0): Relative size of random perturbations of the initial
   *   state. The network has to learn from the solver how to damp them.
   * - WAVE_NOISE_SEED (0)
   *
   * @param withNoise Add the perturbation. Used for the initial state only,
   *   not for the boundary conditions.
   */
  void travellingWave(double x, double y, double t, bool withNoise, double* Q);
} // namespace benchmarks::exahype2::euler::learned_stepper
