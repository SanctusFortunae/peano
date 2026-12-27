// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "TravellingWave.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {
  constexpr double Gamma       = 1.4;
  constexpr double DomainLeft  = -0.1;
  constexpr double DomainWidth = 0.2;

  double readEnvironment(const char* name, double defaultValue) {
    const char* value = std::getenv(name);
    return value == nullptr ? defaultValue : std::atof(value);
  }

  struct Parameters {
    const double amplitude = readEnvironment("WAVE_AMPLITUDE", 0.2);
    const double number    = readEnvironment("WAVE_NUMBER", 1.0);
    const double angle     = readEnvironment("WAVE_ANGLE", 0.0) * M_PI / 180.0;
    const double speed     = readEnvironment("WAVE_SPEED", 1.0);
    const double pressure  = readEnvironment("WAVE_PRESSURE", 1.0);
    const double noise     = readEnvironment("WAVE_NOISE", 0.0);
    const std::uint64_t noiseSeed = static_cast<std::uint64_t>(
      readEnvironment("WAVE_NOISE_SEED", 0.0)
    );
  };

  // Random number from [-1,1] which only depends on the arguments (splitmix64),
  // i.e. neither on the order of the cells nor on the number of threads
  double randomNumber(
    double        x,
    double        y,
    std::uint64_t seed,
    std::uint64_t unknown
  ) {
    std::uint64_t z = static_cast<std::uint64_t>(std::llround((x + 1.0) * 1e7)
                      ) * 0x9E3779B97F4A7C15ULL
                      ^ static_cast<std::uint64_t>(std::llround((y + 1.0) * 1e7))
                      ^ seed * 0xBF58476D1CE4E5B9ULL
                      ^ unknown * 0x94D049BB133111EBULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return 2.0
             * (static_cast<double>(z >> 11) / static_cast<double>(1ULL << 53))
           - 1.0;
  }
} // namespace

void benchmarks::exahype2::euler::learned_stepper::
  travellingWave(double x, double y, double t, bool withNoise, double* Q) {
  static const Parameters wave;

  const double nx       = std::cos(wave.angle);
  const double ny       = std::sin(wave.angle);
  const double position = nx * x + ny * y - wave.speed * t - DomainLeft;

  double rho = 1.0
               + wave.amplitude
                   * std::sin(2.0 * M_PI * wave.number * position / DomainWidth);
  double u = wave.speed * nx;
  double v = wave.speed * ny;
  double p = wave.pressure;

  if (withNoise and wave.noise != 0.0) {
    rho *= 1.0 + wave.noise * randomNumber(x, y, wave.noiseSeed, 0);
    u += wave.noise * wave.speed * randomNumber(x, y, wave.noiseSeed, 1);
    v += wave.noise * wave.speed * randomNumber(x, y, wave.noiseSeed, 2);
    p *= 1.0 + wave.noise * randomNumber(x, y, wave.noiseSeed, 3);
  }

  Q[0] = rho;
  Q[1] = rho * u;
  Q[2] = rho * v;
  Q[3] = p / (Gamma - 1.0) + 0.5 * rho * (u * u + v * v);
}
