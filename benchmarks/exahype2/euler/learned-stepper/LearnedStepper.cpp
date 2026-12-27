// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "LearnedStepper.h"

#include "FluxNetwork.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace {
  using namespace benchmarks::exahype2::euler::learned_stepper;

  constexpr int CalmStepsBeforeReturn = 10;

  std::string readEnvironment(
    const char*        name,
    const std::string& defaultValue
  ) {
    const char* value = std::getenv(name);
    return value == nullptr ? defaultValue : value;
  }

  [[noreturn]] void abortWith(const std::string& message) {
    std::cerr << "learned stepper: " << message << std::endl;
    std::exit(1);
  }

  enum class Mode { Off, Shadow, Replace };

  struct PatchState {
    bool onSolver     = false; // in the current time step
    bool onSolverNext = false; // in the next time step
    int  calmSteps    = 0;
  };

  using Index = std::pair<long, long>;

  struct Stepper {
    Mode   mode              = Mode::Off;
    bool   handBack          = false;
    double disagreementLevel = 0.0;
    Model  model;
    double range[2 * Unknowns];

    // Everything below is protected by the semaphore
    std::mutex                  semaphore;
    std::map<Index, PatchState> patches;
    long                        step     = -1;
    double                      lastTime = -1.0;
    std::ofstream               log, handBackLog;
    // Mean square of the solver's updates over the domain in the previous step
    std::array<double, Unknowns> previousUpdate{};

    struct StepStatistics {
      double                       timeStepSize = 0.0;
      long                         patches = 0, patchesOnNetwork = 0;
      std::array<double, Unknowns> update{}, difference{}; // sums of squares
      double                       mass = 0.0; // of the new solution
    } statistics;

    Stepper() {
      const std::string modeName = readEnvironment(
        "LEARNED_STEPPER_MODE",
        "off"
      );
      if (modeName == "off") {
        return;
      } else if (modeName == "shadow") {
        mode = Mode::Shadow;
      } else if (modeName == "replace") {
        mode = Mode::Replace;
      } else {
        abortWith("LEARNED_STEPPER_MODE has to be off, shadow or replace");
      }

      const std::string handBackName = readEnvironment(
        "LEARNED_STEPPER_HAND_BACK",
        "on"
      );
      if (handBackName != "on" and handBackName != "off") {
        abortWith("LEARNED_STEPPER_HAND_BACK has to be on or off");
      }
      handBack                = mode == Mode::Replace and handBackName == "on";
      const std::string level = readEnvironment(
        "LEARNED_STEPPER_DISAGREEMENT",
        "2.464"
      );
      char* end         = nullptr;
      disagreementLevel = std::strtod(level.c_str(), &end);
      if (end == level.c_str() or *end != '\0' or not(disagreementLevel > 0.0)) {
        abortWith("LEARNED_STEPPER_DISAGREEMENT has to be a positive number");
      }

      // Without this, each core that runs through the mesh would spawn further
      // threads
      torch::set_num_threads(1);
      const std::string directory = readEnvironment(
        "LEARNED_STEPPER_MODEL",
        ""
      );
      if (directory.empty()) {
        abortWith("LEARNED_STEPPER_MODEL is not set");
      }
      std::fill(range, range + 2 * Unknowns, 0.0);
      if (directory != "rusanov") {
        model = Model::load(directory);
        std::copy_n(
          model.range.contiguous().data_ptr<double>(),
          2 * Unknowns,
          range
        );
      }

      log.open("learned-stepper.csv");
      log.precision(16);
      log
        << "time,time_step_size,patches,patches_on_network,relative_difference,mass"
        << std::endl;
      if (handBack) {
        handBackLog.open("hand-back.csv");
        handBackLog.precision(9);
        handBackLog << "time,x,y,now_on,reason,disagreement" << std::endl;
      }
      std::cout
        << "learned stepper: mode " << modeName << ", model " << directory
        << ", hand-back " << (handBack ? "on" : "off") << std::endl;
    }

    ~Stepper() { finishStep(); }

    void finishStep() {
      if (statistics.patches == 0) {
        return;
      }
      double update = 0.0, difference = 0.0;
      for (int unknown = 0; unknown < Unknowns; unknown++) {
        update += statistics.update[unknown];
        difference += statistics.difference[unknown];
        previousUpdate[unknown]
          = statistics.update[unknown]
            / (statistics.patches * VolumesPerAxis * VolumesPerAxis);
      }
      // An unknown which hardly changes must not blow up the relative
      // difference
      const double floor = 1e-4
                           * *std::max_element(
                             previousUpdate.begin(),
                             previousUpdate.end()
                           );
      for (double& value : previousUpdate) {
        value = std::max(value, floor);
      }
      log
        << lastTime << "," << statistics.timeStepSize << ","
        << statistics.patches << "," << statistics.patchesOnNetwork << ","
        << (update != 0.0 ? std::sqrt(difference / update) : 0.0) << ","
        << statistics.mass << "\n";
      statistics = StepStatistics();
    }

    void startStepIfNew(double timeStamp, double timeStepSize) {
      if (timeStamp == lastTime) { // all patches share one time stamp
        return;
      }
      finishStep();
      lastTime                = timeStamp;
      statistics.timeStepSize = timeStepSize;
      step++;
      for (auto& [index, patch] : patches) {
        patch.onSolver = patch.onSolverNext;
      }
    }

    // Is this the index of a patch which uses the solver in this time step?
    // False if there is no such patch, i.e. beyond the domain boundary.
    bool usesSolver(const Index& index) const {
      const auto patch = patches.find(index);
      return patch != patches.end() and patch->second.onSolver;
    }

    bool isWithinTrainingRange(const double* patch) const {
      if (model.network.is_empty()) {
        return true;
      }
      for (int volume = 0; volume < VolumesPerAxis * VolumesPerAxis; volume++) {
        const double* Q = patch + Unknowns * volume;
        const double  u = Q[1] / Q[0], v = Q[2] / Q[0];
        const double  p = 0.4 * (Q[3] - 0.5 * Q[0] * (u * u + v * v));
        const double  values[Unknowns] = {Q[0], u, v, p};
        for (int k = 0; k < Unknowns; k++) {
          if (not(
                range[2 * k] <= values[k] and values[k] <= range[2 * k + 1]
              )) { // also true for nan
            return false;
          }
        }
      }
      return true;
    }

    void decideOnNextStep(
      PatchState&          patch,
      double               disagreement,
      bool                 withinRange,
      const PatchPosition& position
    ) {
      const bool disagrees = not(
        disagreement <= disagreementLevel
      ); // also true for nan
      const bool calm = disagreement < 0.5 * disagreementLevel and withinRange;
      patch.calmSteps = calm ? patch.calmSteps + 1 : 0;
      const char* reason = nullptr;
      if ((disagrees or not withinRange) and not patch.onSolverNext) {
        reason = disagrees ? "disagreement" : "range";
      } else if (patch.onSolverNext and patch.calmSteps >= CalmStepsBeforeReturn) {
        reason = "calm";
      }
      if (reason != nullptr) {
        patch.onSolverNext = not patch.onSolverNext;
        handBackLog
          << lastTime << "," << position.x << "," << position.y << ","
          << (patch.onSolverNext ? "solver" : "network") << "," << reason << ","
          << disagreement << "\n";
      }
    }
  };
} // namespace

void benchmarks::exahype2::euler::learned_stepper::applyLearnedStepper(
  const double*        patchWithHalo,
  double*              patch,
  double               timeStamp,
  double               timeStepSize,
  const PatchPosition& position
) {
  static Stepper stepper;
  if (stepper.mode == Mode::Off or not(timeStepSize > 0.0)) {
    return;
  }

  const Index index{
    std::lround(position.x / position.size - 0.5),
    std::lround(position.y / position.size - 0.5)};
  bool useNetwork    = false;
  bool solverSide[4] = {false, false, false, false}; // left, right, bottom, top
  {
    std::lock_guard<std::mutex> lock(stepper.semaphore);
    stepper.startStepIfNew(timeStamp, timeStepSize);
    useNetwork = stepper.mode == Mode::Replace
                 and not(
                   stepper.handBack
                   and (stepper.step == 0 or stepper.patches[index].onSolver)
                 );
    const long patchesPerAxis = std::lround(
      position.domainSize / position.size
    );
    const long offsets[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int side = 0; side < 4 and useNetwork; side++) {
      Index neighbour{
        index.first + offsets[side][0],
        index.second + offsets[side][1]};
      if (position.periodic) {
        neighbour.first  = (neighbour.first + patchesPerAxis) % patchesPerAxis;
        neighbour.second = (neighbour.second + patchesPerAxis) % patchesPerAxis;
      }
      solverSide[side] = stepper.usesSolver(neighbour);
    }
  }

  // The learned update. Faces shared with a patch on the solver use the
  // solver's flux.
  double learnedPatch[OutputSize];
  {
    torch::InferenceMode noGradients;
    auto  useRusanov = torch::zeros({FacesPerPatch}, torch::kBool);
    bool* face       = useRusanov.data_ptr<bool>();
    for (int k = 0; k < VolumesPerAxis; k++) {
      face[(VolumesPerAxis + 1) * k]                           = solverSide[0];
      face[(VolumesPerAxis + 1) * k + VolumesPerAxis]          = solverSide[1];
      face[FacesPerAxis + k]                                   = solverSide[2];
      face[FacesPerAxis + VolumesPerAxis * VolumesPerAxis + k] = solverSide[3];
    }
    auto input = torch::from_blob(
      const_cast<double*>(patchWithHalo),
      {1, InputSize},
      torch::kDouble
    );
    auto rate = stepper.model
                  .update(
                    input,
                    torch::
                      full({1}, position.size / VolumesPerAxis, torch::kDouble),
                    useRusanov
                  )
                  .contiguous();
    const double* rateData = rate.data_ptr<double>();
    for (int j = 0; j < VolumesPerAxis; j++) {
      for (int i = 0; i < VolumesPerAxis; i++) {
        for (int unknown = 0; unknown < Unknowns; unknown++) {
          const int entry     = unknown + Unknowns * (i + VolumesPerAxis * j);
          const int entryHalo = unknown
                                + Unknowns
                                    * (i + 1 + VolumesPerAxisWithHalo * (j + 1));
          learnedPatch[entry] = patchWithHalo[entryHalo]
                                + timeStepSize * rateData[entry];
        }
      }
    }
  }

  std::array<double, Unknowns> update{}, difference{};
  for (int j = 0; j < VolumesPerAxis; j++) {
    for (int i = 0; i < VolumesPerAxis; i++) {
      for (int unknown = 0; unknown < Unknowns; unknown++) {
        const int entry     = unknown + Unknowns * (i + VolumesPerAxis * j);
        const int entryHalo = unknown
                              + Unknowns
                                  * (i + 1 + VolumesPerAxisWithHalo * (j + 1));
        const double byUpdate  = patch[entry] - patchWithHalo[entryHalo];
        const double byNetwork = learnedPatch[entry] - patch[entry];
        update[unknown] += byUpdate * byUpdate;
        difference[unknown] += byNetwork * byNetwork;
      }
    }
  }
  if (useNetwork) {
    std::copy_n(learnedPatch, OutputSize, patch);
  }
  double mass = 0.0;
  for (int volume = 0; volume < VolumesPerAxis * VolumesPerAxis; volume++) {
    mass += patch[Unknowns * volume];
  }
  mass *= (position.size / VolumesPerAxis) * (position.size / VolumesPerAxis);
  const bool withinRange = stepper.isWithinTrainingRange(patch);

  std::lock_guard<std::mutex> lock(stepper.semaphore);
  stepper.statistics.patches++;
  stepper.statistics.patchesOnNetwork += useNetwork ? 1 : 0;
  stepper.statistics.mass += mass;
  // Not a number propagates, i.e. raises the alarm. An unknown which has not
  // changed at all in the previous step is left out.
  double disagreement = 0.0; // remains 0 in the first time step
  for (int unknown = 0; unknown < Unknowns; unknown++) {
    stepper.statistics.update[unknown] += update[unknown];
    stepper.statistics.difference[unknown] += difference[unknown];
    if (stepper.step > 0 and stepper.previousUpdate[unknown] != 0.0) {
      disagreement += difference[unknown] / (VolumesPerAxis * VolumesPerAxis)
                      / stepper.previousUpdate[unknown];
    }
  }
  if (stepper.handBack) {
    stepper.decideOnNextStep(
      stepper.patches[index],
      std::sqrt(disagreement / Unknowns),
      withinRange,
      position
    );
  }
}
