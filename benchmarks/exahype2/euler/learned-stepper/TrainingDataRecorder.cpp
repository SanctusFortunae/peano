// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "TrainingDataRecorder.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <vector>

namespace {
  constexpr int Unknowns               = 4;
  constexpr int VolumesPerAxis         = 9;
  constexpr int VolumesPerAxisWithHalo = VolumesPerAxis + 2;
  constexpr int InputSize              = Unknowns * VolumesPerAxisWithHalo
                            * VolumesPerAxisWithHalo;
  constexpr int OutputSize = Unknowns * VolumesPerAxis * VolumesPerAxis;

  int readEnvironment(const char* name, int defaultValue) {
    const char* value = std::getenv(name);
    return value == nullptr ? defaultValue : std::atoi(value);
  }

  struct Recorder {
    std::ofstream file;
    std::mutex    semaphore;
    const int     every      = std::max(1, readEnvironment("RECORD_EVERY", 1));
    const int     maxSteps   = readEnvironment("RECORD_STEPS", 0);
    long          step       = -1;
    long          samples    = 0;
    double        lastTime   = -1.0;
    bool          recordStep = false;
    long          recorded   = 0; // number of time steps

    Recorder() {
      const char* name = std::getenv("RECORD_FILE");
      if (name == nullptr) {
        return;
      }
      file.open(name, std::ios::binary);
      if (not file) {
        std::cerr << "cannot write to RECORD_FILE " << name << std::endl;
        std::exit(1);
      }
      const std::int32_t sizes[2] = {InputSize, OutputSize};
      file.write("EXLS", 4);
      file.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
    }

    ~Recorder() {
      if (file.is_open()) {
        std::cout
          << "recorded " << samples << " patch updates from " << recorded
          << " time steps" << std::endl;
      }
    }
  };
} // namespace

void benchmarks::exahype2::euler::learned_stepper::recordPatchUpdate(
  const double* patchWithHalo,
  const double* patch,
  double        timeStamp,
  double        timeStepSize,
  double        patchSize
) {
  static Recorder recorder;
  if (not recorder.file.is_open() or not(timeStepSize > 0.0)) {
    return;
  }

  std::lock_guard<std::mutex> lock(recorder.semaphore);
  if (timeStamp != recorder.lastTime) { // all patches share one time stamp
    recorder.lastTime = timeStamp;
    recorder.step++;
    recorder.recordStep
      = recorder.step % recorder.every == 0
        and (recorder.maxSteps <= 0 or recorder.recorded < recorder.maxSteps);
    recorder.recorded += recorder.recordStep ? 1 : 0;
  }
  if (not recorder.recordStep) {
    return;
  }

  std::vector<float> sample;
  sample.reserve(3 + InputSize + OutputSize);
  sample.push_back(static_cast<float>(timeStamp));
  sample.push_back(static_cast<float>(timeStepSize));
  sample.push_back(static_cast<float>(patchSize / VolumesPerAxis));
  for (int k = 0; k < InputSize; k++) {
    sample.push_back(static_cast<float>(patchWithHalo[k]));
  }
  // The differences are tiny compared to the values. They are therefore
  // computed in double precision, and only the outcome is rounded.
  for (int j = 0; j < VolumesPerAxis; j++) {
    for (int i = 0; i < VolumesPerAxis; i++) {
      for (int unknown = 0; unknown < Unknowns; unknown++) {
        const double newValue = patch
          [unknown + Unknowns * (i + VolumesPerAxis * j)];
        const double oldValue = patchWithHalo
          [unknown + Unknowns * (i + 1 + VolumesPerAxisWithHalo * (j + 1))];
        sample.push_back(
          static_cast<float>((newValue - oldValue) / timeStepSize)
        );
      }
    }
  }
  recorder.file.write(
    reinterpret_cast<const char*>(sample.data()),
    sample.size() * sizeof(float)
  );
  recorder.samples++;
}
