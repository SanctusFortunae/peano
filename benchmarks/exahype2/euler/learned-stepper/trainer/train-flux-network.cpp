// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
//
// Train the network of FluxNetwork.h on the patch updates written by
// TrainingDataRecorder.cpp. The target is the solver's update of a whole patch,
// i.e. the trainer never tells the network which damping the solver has used.
#include "FluxNetwork.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace benchmarks::exahype2::euler::learned_stepper;

namespace {
  constexpr int MetaDataSize = 3; // time stamp, time step size, volume size
  constexpr int SampleSize   = MetaDataSize + InputSize + OutputSize;
  constexpr int ChunkSize    = 2048; // patches evaluated at once outside of the
                                     // training

  [[noreturn]] void abortWith(const std::string& message) {
    std::cerr << message << std::endl;
    std::exit(1);
  }

  template <typename Number>
  Number toNumber(const std::string& argument, const std::string& value) {
    std::istringstream stream(value);
    Number             result;
    if (not(stream >> result) or not stream.eof()) {
      abortWith("invalid value " + value + " for " + argument);
    }
    return result;
  }

  // The samples remain in single precision, as they might be large
  struct Samples {
    torch::Tensor data; // [number of samples, SampleSize]

    int64_t       size() const { return data.size(0); }
    torch::Tensor volumeSize(const torch::Tensor& rows) const {
      return column(rows, 2, 3).squeeze(1);
    }
    torch::Tensor input(const torch::Tensor& rows) const {
      return column(rows, MetaDataSize, MetaDataSize + InputSize);
    }
    torch::Tensor update(const torch::Tensor& rows) const {
      return column(rows, MetaDataSize + InputSize, SampleSize);
    }

    torch::Tensor column(const torch::Tensor& rows, int from, int to) const {
      return data.index_select(0, rows).slice(1, from, to).to(torch::kDouble);
    }
  };

  Samples readSamples(const std::vector<std::string>& files) {
    constexpr int64_t    HeaderSize = 4 + 2 * sizeof(std::int32_t);
    std::vector<int64_t> samplesPerFile;
    int64_t              total = 0;
    for (const auto& file : files) {
      std::ifstream input(file, std::ios::binary);
      char          identifier[4] = {};
      std::int32_t  sizes[2]      = {};
      input.read(identifier, 4);
      input.read(reinterpret_cast<char*>(sizes), sizeof(sizes));
      if (not input or std::string(identifier, 4) != "EXLS" or sizes[0] != InputSize or sizes[1] != OutputSize) {
        abortWith(file + " does not hold training data");
      }
      samplesPerFile.push_back(
        (std::filesystem::file_size(file) - HeaderSize)
        / (SampleSize * sizeof(float))
      );
      total += samplesPerFile.back();
    }
    Samples samples{torch::empty({total, SampleSize}, torch::kFloat)};
    float*  target = samples.data.data_ptr<float>();
    for (size_t i = 0; i < files.size(); i++) {
      std::ifstream input(files[i], std::ios::binary);
      input.seekg(HeaderSize);
      input.read(
        reinterpret_cast<char*>(target),
        samplesPerFile[i] * SampleSize * sizeof(float)
      );
      target += samplesPerFile[i] * SampleSize;
    }
    return samples;
  }

  // Standard deviation of the solver's update per unknown, repeated for each
  // volume -> [OutputSize]
  torch::Tensor standardDeviationOfUpdate(const Samples& samples) {
    auto sum     = torch::zeros({Unknowns}, torch::kDouble),
         squares = torch::zeros({Unknowns}, torch::kDouble);
    for (int64_t i = 0; i < samples.size(); i += ChunkSize) {
      auto update = samples
                      .update(torch::arange(
                        i,
                        std::min<int64_t>(i + ChunkSize, samples.size())
                      ))
                      .view({-1, Unknowns});
      sum += update.sum(0);
      squares += update.pow(2).sum(0);
    }
    const double entries = static_cast<double>(
      samples.size() * VolumesPerAxis * VolumesPerAxis
    );
    auto variance = squares / entries - (sum / entries).pow(2);
    return variance.clamp_min(1e-24).sqrt().repeat(
      {VolumesPerAxis * VolumesPerAxis}
    );
  }

  // Relative difference (root mean square) between the model's and the solver's
  // update
  double relativeError(Model& model, const Samples& samples) {
    torch::NoGradGuard noGradients;
    double             error = 0.0, reference = 0.0;
    for (int64_t i = 0; i < samples.size(); i += ChunkSize) {
      auto rows = torch::arange(
        i,
        std::min<int64_t>(i + ChunkSize, samples.size())
      );
      auto update = samples.update(rows);
      error += (model.update(samples.input(rows), samples.volumeSize(rows))
                - update)
                 .pow(2)
                 .sum()
                 .item<double>();
      reference += update.pow(2).sum().item<double>();
    }
    return std::sqrt(error / reference);
  }

  // Input scaling, damping scale and range of the training data
  void initialiseScaling(Model& model, const std::vector<Samples>& groups) {
    int64_t total = 0;
    for (const auto& group : groups) {
      total += group.size();
    }
    // Roughly 20,000 patches, evenly spread over all samples
    const int64_t              stride = std::max<int64_t>(1, total / 20000);
    std::vector<torch::Tensor> selection;
    auto minimum = torch::full({Unknowns}, INFINITY, torch::kDouble),
         maximum = -minimum;
    for (const auto& group : groups) {
      selection.push_back(group.input(torch::arange(0, group.size(), stride)));
      for (int64_t i = 0; i < group.size(); i += ChunkSize) {
        auto input = group.input(
          torch::arange(i, std::min<int64_t>(i + ChunkSize, group.size()))
        );
        for (const auto& side : {model.faces.left, model.faces.right}) {
          // Faces along x only, as the momentum of the others is swapped. This
          // skips the halo below and above the patch.
          auto Q   = Faces::gather(input, side).slice(1, 0, FacesPerAxis);
          auto rho = Q.select(-1, 0);
          auto primitives = torch::stack(
                              {rho,
                               Q.select(-1, 1) / rho,
                               Q.select(-1, 2) / rho,
                               pressure(Q)},
                              -1
          )
                              .view({-1, Unknowns});
          minimum = torch::minimum(minimum, primitives.amin(0));
          maximum = torch::maximum(maximum, primitives.amax(0));
        }
      }
    }
    auto patches = torch::cat(selection);
    auto QL = Faces::gather(patches, model.faces.left).reshape({-1, Unknowns});
    auto QR = Faces::gather(patches, model.faces.right).reshape({-1, Unknowns});
    auto input         = torch::cat({QL, QR}, 1);
    model.inputMean    = input.mean(0);
    model.inputStd     = input.std(0).clamp_min(1e-8);
    model.dampingScale = rusanovDamping(QL, QR).mean()
                         * torch::ones({Unknowns}, torch::kDouble);
    auto margin = 0.1 * (maximum - minimum);
    model.range = torch::stack({minimum - margin, maximum + margin}, 1)
                    .reshape({2 * Unknowns});
  }

  void printUsage() {
    std::cout
      << R"(Usage: train-flux-network --train FILE... [--train FILE...] --test FILE... --output DIRECTORY [options]

  --train FILE...       Training data. Each --train starts a new group, and the
                        error of a sample is measured relative to the updates of
                        its own group. Use one group for smooth and one for
                        perturbed initial data, as their updates differ in size.
  --test FILE...        Data of waves which are not part of the training
  --output DIRECTORY    Directory for the trained network
  --iterations N        (default: 60000)
  --hidden N            Neurons per hidden layer (default: 64)
  --batch N             Patches per iteration (default: 64)
  --learning-rate R     Initial learning rate, falls to zero (default: 0.001)
  --seed N              (default: 1)
  --threads N           (default: 4)
)";
  }
} // namespace

int main(int argc, char** argv) {
  std::vector<std::vector<std::string>> trainFiles;
  std::vector<std::string>              testFiles;
  std::string                           output;
  int    iterations = 60000, hidden = 64, batch = 64, seed = 1, threads = 4;
  double learningRate = 1e-3;

  std::vector<std::string>* files = nullptr;
  for (int i = 1; i < argc; i++) {
    const std::string argument = argv[i];
    if (argument == "--help" or argument == "-h") {
      printUsage();
      return 0;
    } else if (argument == "--train") {
      trainFiles.emplace_back();
      files = &trainFiles.back();
    } else if (argument == "--test") {
      files = &testFiles;
    } else if (argument.starts_with("--")) {
      if (i + 1 >= argc) {
        abortWith("no value for " + argument);
      }
      const std::string value = argv[++i];
      files                   = nullptr;
      if (argument == "--output") {
        output = value;
      } else if (argument == "--iterations") {
        iterations = toNumber<int>(argument, value);
      } else if (argument == "--hidden") {
        hidden = toNumber<int>(argument, value);
      } else if (argument == "--batch") {
        batch = toNumber<int>(argument, value);
      } else if (argument == "--learning-rate") {
        learningRate = toNumber<double>(argument, value);
      } else if (argument == "--seed") {
        seed = toNumber<int>(argument, value);
      } else if (argument == "--threads") {
        threads = toNumber<int>(argument, value);
      } else {
        abortWith("unknown argument " + argument);
      }
    } else if (files != nullptr) {
      files->push_back(argument);
    } else {
      abortWith("unknown argument " + argument);
    }
  }
  if (trainFiles.empty() or testFiles.empty() or output.empty()) {
    printUsage();
    return 1;
  }

  if (iterations < 1 or hidden < 1 or batch < 1 or threads < 1 or not(learningRate > 0.0)) {
    abortWith(
      "iterations, hidden, batch, threads and learning-rate have to be positive"
    );
  }

  torch::manual_seed(seed);
  torch::set_num_threads(threads);
  std::filesystem::create_directories(output);

  std::vector<Samples>       groups;
  std::vector<torch::Tensor> groupStandardDeviation;
  std::vector<int64_t>       groupEnd;
  for (const auto& group : trainFiles) {
    groups.push_back(readSamples(group));
    if (groups.back().size() == 0) {
      abortWith("a group of training data is empty");
    }
    groupStandardDeviation.push_back(standardDeviationOfUpdate(groups.back()));
    groupEnd.push_back(
      (groupEnd.empty() ? 0 : groupEnd.back()) + groups.back().size()
    );
    std::printf(
      "training group %zu: %ld patches\n",
      groups.size(),
      static_cast<long>(groups.back().size())
    );
  }
  const Samples test = readSamples(testFiles);
  std::printf("test data: %ld patches\n", static_cast<long>(test.size()));
  if (test.size() == 0) {
    abortWith("the test data are empty");
  }

  Model model;
  // Without a network, the model equals the solver. If not, the data do not fit
  // to the formulae in FluxNetwork.h.
  const double selfTest = relativeError(model, test);
  std::printf(
    "self-test, Rusanov's damping vs. recorded updates: relative error %.2e\n",
    selfTest
  );
  if (not(selfTest < 1e-3)) {
    abortWith("the training data do not stem from the Rusanov solver");
  }

  initialiseScaling(model, groups);
  model.network = DampingNetwork(hidden);
  // The flux contains the exact Euler flux. So even random weights yield a
  // small error.
  std::printf(
    "untrained network: relative error on test data %.4f%%\n",
    100.0 * relativeError(model, test)
  );
  torch::optim::Adam optimiser(
    model.network->parameters(),
    torch::optim::AdamOptions(learningRate)
  );

  const auto start       = std::chrono::steady_clock::now();
  double     runningLoss = 0.0;
  for (int iteration = 1; iteration <= iterations; iteration++) {
    for (auto& parameters : optimiser.param_groups()) {
      static_cast<torch::optim::AdamOptions&>(parameters.options())
        .lr(
          learningRate * 0.5
          * (1.0 + std::cos(M_PI * (iteration - 1) / iterations))
        );
    }

    // Draw from all samples, i.e. a group's share of the batch reflects its
    // size
    auto draw = torch::randint(groupEnd.back(), {batch}, torch::kLong);
    std::vector<torch::Tensor> inputs, volumeSizes, updates, standardDeviations;
    for (size_t group = 0; group < groups.size(); group++) {
      const int64_t begin = group == 0 ? 0 : groupEnd[group - 1];
      auto          rows  = draw.masked_select(
                    (draw >= begin).logical_and(draw < groupEnd[group])
                  )
                  - begin;
      inputs.push_back(groups[group].input(rows));
      volumeSizes.push_back(groups[group].volumeSize(rows));
      updates.push_back(groups[group].update(rows));
      standardDeviations.push_back(
        groupStandardDeviation[group].expand({rows.size(0), OutputSize})
      );
    }
    auto prediction = model.update(torch::cat(inputs), torch::cat(volumeSizes));
    auto loss       = ((prediction - torch::cat(updates))
                 / torch::cat(standardDeviations))
                  .pow(2)
                  .mean();
    optimiser.zero_grad();
    loss.backward();
    optimiser.step();

    runningLoss += loss.item<double>();
    if (iteration % 1000 == 0) {
      const std::chrono::duration<double>
        time = std::chrono::steady_clock::now() - start;
      std::printf(
        "iteration %6d | training loss %.3e | relative error on test data %.4f%% | %.0f s\n",
        iteration,
        runningLoss / 1000,
        100.0 * relativeError(model, test),
        time.count()
      );
      std::fflush(stdout);
      runningLoss = 0.0;
    }
  }

  model.save(output);
  std::printf(
    "saved network to %s | relative error on test data %.4f%%\n",
    output.c_str(),
    100.0 * relativeError(model, test)
  );
  return 0;
}
