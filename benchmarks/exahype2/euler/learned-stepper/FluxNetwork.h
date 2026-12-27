// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
//
// Learned Finite Volume update of a 2d Euler patch in flux form. The header is
// shared by the simulation (LearnedStepper.cpp) and by the trainer
// (train-flux-network.cpp), so both use the same formulae.
//
// For the face between two volumes with the states QL and QR, the flux is
//
//   F = (f(QL) + f(QR)) / 2 - d * (QR - QL) / 2
//
// with the exact Euler flux f. This is the shape of the Rusanov flux, but the
// damping d >= 0 (one value per unknown) comes from a small neural network
// which sees QL and QR. Rusanov uses the maximum eigenvalue instead.
//
// - Both patches next to a face compute the same flux, so the scheme conserves
//   mass, momentum and energy whatever the network predicts.
// - F(Q,Q) = f(Q), i.e. the flux is consistent.
//
// Faces along y use the same network. Their two momentum components are swapped
// before and after the evaluation.
#pragma once

#include <string>
#include <torch/torch.h>
#include <vector>

namespace benchmarks::exahype2::euler::learned_stepper {
  constexpr int Unknowns               = 4; // density, momentum (2), energy
  constexpr int VolumesPerAxis         = 9;
  constexpr int VolumesPerAxisWithHalo = VolumesPerAxis + 2;
  constexpr int InputSize              = Unknowns * VolumesPerAxisWithHalo
                            * VolumesPerAxisWithHalo;
  constexpr int OutputSize = Unknowns * VolumesPerAxis * VolumesPerAxis;
  // Number of faces with a normal along x (or y)
  constexpr int FacesPerAxis  = VolumesPerAxis * (VolumesPerAxis + 1);
  constexpr int FacesPerPatch = 2 * FacesPerAxis;

  // Pressure and Euler flux along the face normal. The last dimension of Q
  // holds the density, the normal momentum, the tangential momentum and the
  // energy.
  inline torch::Tensor pressure(const torch::Tensor& Q) {
    auto rho = Q.select(-1, 0), normal = Q.select(-1, 1),
         tangential = Q.select(-1, 2), energy = Q.select(-1, 3);
    return 0.4
           * (energy - 0.5 * (normal * normal + tangential * tangential) / rho);
  }

  inline torch::Tensor eulerFlux(const torch::Tensor& Q) {
    auto rho = Q.select(-1, 0), normal = Q.select(-1, 1),
         tangential = Q.select(-1, 2), energy = Q.select(-1, 3);
    auto p = pressure(Q);
    return torch::stack(
      {normal,
       normal * normal / rho + p,
       normal * tangential / rho,
       normal / rho * (energy + p)},
      -1
    );
  }

  // Rusanov's damping, i.e. the larger one of the two volumes' maximum
  // eigenvalues
  inline torch::Tensor rusanovDamping(
    const torch::Tensor& QL,
    const torch::Tensor& QR
  ) {
    auto maxEigenvalue = [](const torch::Tensor& Q) {
      return (Q.select(-1, 1) / Q.select(-1, 0)).abs()
             + (1.4 * pressure(Q) / Q.select(-1, 0)).sqrt();
    };
    return torch::maximum(maxEigenvalue(QL), maxEigenvalue(QR))
      .unsqueeze(-1)
      .expand_as(QL);
  }

  // Positions of the unknowns left and right (below and above) of each face
  // within the patch with halo. The faces along x come first (row by row), then
  // the faces along y. The diagonal halo volumes are not touched by any face.
  struct Faces {
    torch::Tensor left, right;

    Faces() {
      auto position = [](int unknown, int i, int j) -> int64_t {
        return unknown + Unknowns * (i + VolumesPerAxisWithHalo * j);
      };
      constexpr int        swapped[Unknowns] = {0, 2, 1, 3};
      std::vector<int64_t> l, r;
      for (int j = 1; j <= VolumesPerAxis; j++)
        for (int i = 0; i <= VolumesPerAxis; i++)
          for (int unknown = 0; unknown < Unknowns; unknown++) {
            l.push_back(position(unknown, i, j));
            r.push_back(position(unknown, i + 1, j));
          }
      for (int j = 0; j <= VolumesPerAxis; j++)
        for (int i = 1; i <= VolumesPerAxis; i++)
          for (int unknown = 0; unknown < Unknowns; unknown++) {
            l.push_back(position(swapped[unknown], i, j));
            r.push_back(position(swapped[unknown], i, j + 1));
          }
      left  = torch::tensor(l);
      right = torch::tensor(r);
    }

    // [number of patches, InputSize] -> [number of patches, FacesPerPatch,
    // Unknowns]
    static torch::Tensor gather(
      const torch::Tensor& patches,
      const torch::Tensor& side
    ) {
      return patches.index_select(1, side).view(
        {patches.size(0), FacesPerPatch, Unknowns}
      );
    }
  };

  // Two hidden layers: the two states of a face in, one damping per unknown out
  struct DampingNetworkImpl: torch::nn::Module {
    torch::nn::Linear layer1{nullptr}, layer2{nullptr}, layer3{nullptr};

    explicit DampingNetworkImpl(int hidden) {
      layer1 = register_module(
        "layer1",
        torch::nn::Linear(2 * Unknowns, hidden)
      );
      layer2 = register_module("layer2", torch::nn::Linear(hidden, hidden));
      layer3 = register_module("layer3", torch::nn::Linear(hidden, Unknowns));
      to(torch::kDouble);
    }

    torch::Tensor forward(torch::Tensor x) {
      x = torch::silu(layer1->forward(x));
      x = torch::silu(layer2->forward(x));
      return layer3->forward(x);
    }
  };
  TORCH_MODULE(DampingNetwork);

  struct Model {
    // Without a network, the model uses Rusanov's damping, i.e. reproduces the
    // solver
    DampingNetwork network{nullptr};
    torch::Tensor  inputMean, inputStd; // per network input
    torch::Tensor  dampingScale;        // unit of the network's output
    // Minimum and maximum of density, velocity (2) and pressure in the training
    // data
    torch::Tensor range;
    Faces         faces;

    torch::Tensor damping(const torch::Tensor& QL, const torch::Tensor& QR) {
      if (network.is_empty()) {
        return rusanovDamping(QL, QR);
      }
      auto input = (torch::cat({QL, QR}, -1) - inputMean) / inputStd;
      return torch::softplus(network->forward(input)) * dampingScale;
    }

    // Rate of change (new patch - old patch) / dt.
    //
    // patches:     [number of patches, InputSize], double precision
    // volumeSize:  [number of patches]
    // useRusanov:  optional, [FacesPerPatch]. Faces which use Rusanov's damping
    //              instead of the network's.
    // Returns [number of patches, OutputSize].
    torch::Tensor update(
      const torch::Tensor& patches,
      const torch::Tensor& volumeSize,
      const torch::Tensor& useRusanov = {}
    ) {
      const auto n  = patches.size(0);
      auto       QL = Faces::gather(patches, faces.left);
      auto       QR = Faces::gather(patches, faces.right);
      auto       d  = damping(QL, QR);
      if (useRusanov.defined()) {
        d = torch::where(
          useRusanov.view({1, FacesPerPatch, 1}),
          rusanovDamping(QL, QR),
          d
        );
      }
      auto F  = 0.5 * (eulerFlux(QL) + eulerFlux(QR)) - 0.5 * d * (QR - QL);
      auto Fx = F.slice(1, 0, FacesPerAxis)
                  .view({n, VolumesPerAxis, VolumesPerAxis + 1, Unknowns});
      auto Fy = F.slice(1, FacesPerAxis)
                  .view({n, VolumesPerAxis + 1, VolumesPerAxis, Unknowns})
                  .index_select(3, torch::tensor({0, 2, 1, 3}));
      auto difference = Fx.slice(2, 1) - Fx.slice(2, 0, VolumesPerAxis)
                        + Fy.slice(1, 1) - Fy.slice(1, 0, VolumesPerAxis);
      return -difference.reshape({n, OutputSize}) / volumeSize.view({n, 1});
    }

    void save(const std::string& directory) {
      torch::save(network, directory + "/network.pt");
      torch::save(
        std::vector<torch::Tensor>{inputMean, inputStd, dampingScale, range},
        directory + "/scaling.pt"
      );
    }

    static Model load(const std::string& directory) {
      Model                      model;
      std::vector<torch::Tensor> scaling;
      torch::load(scaling, directory + "/scaling.pt");
      model.inputMean    = scaling.at(0);
      model.inputStd     = scaling.at(1);
      model.dampingScale = scaling.at(2);
      model.range        = scaling.at(3);
      // The first layer's weights tell us the size of the hidden layers
      torch::serialize::InputArchive archive, layer1;
      torch::Tensor                  weight;
      archive.load_from(directory + "/network.pt");
      archive.read("layer1", layer1);
      layer1.read("weight", weight);
      model.network = DampingNetwork(static_cast<int>(weight.size(0)));
      torch::load(model.network, directory + "/network.pt");
      model.network->eval();
      return model;
    }
  };
} // namespace benchmarks::exahype2::euler::learned_stepper
