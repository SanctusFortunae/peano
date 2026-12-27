// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

namespace benchmarks::exahype2::euler::learned_stepper {
  /**
   * Write one patch update of the solver to a file, i.e. one training sample
   *
   * The routine only reads the patches. It does nothing unless the environment
   * variable RECORD_FILE is set:
   *
   * - RECORD_FILE: Name of the file.
   * - RECORD_EVERY (1): Record every n-th time step only.
   * - RECORD_STEPS (0): Record no more than this number of time steps, 0 means
   *   no limit.
   *
   * The file starts with the four characters EXLS and the 32 bit integers
   * InputSize and OutputSize. Each sample then consists of single precision
   * numbers:
   *
   * - time stamp, time step size, volume size;
   * - the old patch including its halo, i.e. the kernel's input. ExaHyPE does
   *   not fill the diagonal halo volumes;
   * - the solver's update (new patch - old patch) / time step size.
   *
   * @param patchWithHalo Old patch including halo.
   * @param patch         New patch as computed by the solver.
   */
  void recordPatchUpdate(
    const double* patchWithHalo,
    const double* patch,
    double        timeStamp,
    double        timeStepSize,
    double        patchSize
  );
} // namespace benchmarks::exahype2::euler::learned_stepper
