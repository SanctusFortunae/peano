// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
//
// The header deliberately includes neither LibTorch nor Peano headers.
#pragma once

namespace benchmarks::exahype2::euler::learned_stepper {
  /**
   * Position of a patch within the regular mesh over a square domain
   */
  struct PatchPosition {
    double x, y; // centre relative to the lower left corner of the domain
    double size;
    double domainSize;
    bool   periodic;
  };

  /**
   * Compare the solver's patch update with the learned one, or replace it
   *
   * Has to be called once per patch and time step, right after the solver has
   * updated the patch. The behaviour is controlled by environment variables,
   * which are read once:
   *
   * - LEARNED_STEPPER_MODE:
   *   - off (default): Do nothing.
   *   - shadow: Evaluate the network and log its difference to the solver. The
   *     simulation does not change.
   *   - replace: Overwrite the solver's new patch with the network's.
   * - LEARNED_STEPPER_MODEL: Directory written by train-flux-network. The
   *   value rusanov uses Rusanov's damping instead of a network. The outcome
   *   then has to equal the solver up to round-off, i.e. this is a self-test.
   * - LEARNED_STEPPER_HAND_BACK: on (default) or off, @see below.
   * - LEARNED_STEPPER_DISAGREEMENT (2.464): Alarm level of the hand-back.
   *
   * With the hand-back, a patch returns to the solver if
   *
   * - the network's and the solver's update differ too much. The measure is
   *   the root mean square of the difference relative to the root mean square
   *   of the solver's updates over the whole domain in the previous time step;
   * - the density, velocity or pressure of its new solution leaves the range of
   *   the training data (plus 10 per cent).
   *
   * It returns to the network after ten calm time steps in a row, i.e. steps in
   * which the difference is below half of the alarm level and the solution is
   * within the range. A decision holds from the next time step on, and the
   * first time step always uses the solver. Where a network patch meets a
   * solver patch, both use the solver's flux, i.e. mass, momentum and energy
   * are conserved.
   *
   * The solver's update is always computed, so replacing it does not save any
   * time in this benchmark.
   *
   * learned-stepper.csv in the working directory holds one line per time step.
   * With the hand-back, hand-back.csv holds one line per patch that changes
   * sides.
   *
   * @param patchWithHalo Old patch including halo, i.e. the solver's input.
   * @param patch         New patch as computed by the solver.
   */
  void applyLearnedStepper(
    const double*        patchWithHalo,
    double*              patch,
    double               timeStamp,
    double               timeStepSize,
    const PatchPosition& position
  );
} // namespace benchmarks::exahype2::euler::learned_stepper
