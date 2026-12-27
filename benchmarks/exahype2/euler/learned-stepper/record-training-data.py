# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Run the learned-stepper executable for many travelling waves and record the solver's updates

The waves are drawn at random with fixed seeds, i.e. the data are reproducible.
The script writes OUTPUT/smooth-*, OUTPUT/perturbed-* and OUTPUT/test-*. Each
directory holds the samples (samples.bin) and the output of one run. The test
waves are not part of the training data. OUTPUT/waves.json lists all waves.

The perturbed waves start with random noise. Only the first time steps are
recorded, i.e. those in which the solver damps the noise. A network which has
never seen this develops oscillations.

"""
import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys

NOISE_LEVELS = [0.002, 0.01, 0.03]


def draw_waves(name, seed, number):
    generator = random.Random(seed)
    return {
        f"{name}-{i}": {
            "WAVE_AMPLITUDE": round(generator.uniform(0.05, 0.3), 4),
            "WAVE_NUMBER": generator.choice([1, 2, 3]),
            "WAVE_ANGLE": round(generator.uniform(0.0, 360.0), 2),
            "WAVE_SPEED": round(generator.uniform(0.5, 1.5), 4),
            "WAVE_PRESSURE": round(generator.uniform(0.5, 2.0), 4),
        }
        for i in range(number)
    }


def run(executable, directory, variables):
    os.makedirs(directory, exist_ok=True)
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAVE_", "RECORD_", "LEARNED_STEPPER_"))
    }
    environment.update({key: str(value) for key, value in variables.items()})
    with open(os.path.join(directory, "run.log"), "w") as log:
        return subprocess.run(
            [executable], cwd=directory, env=environment, stdout=log, stderr=log
        ).returncode


parser = argparse.ArgumentParser(
    description="Record training data for the learned stepper"
)
parser.add_argument(
    "--executable",
    default="build/learned-stepper",
    help="Outcome of learned-stepper.py (default: build/learned-stepper)",
)
parser.add_argument(
    "--output", default="data", help="Directory for the data (default: data)"
)
parser.add_argument(
    "--smooth", type=int, default=100, help="Number of smooth waves (default: 100)"
)
parser.add_argument(
    "--perturbed",
    type=int,
    default=18,
    help="Number of waves with noise (default: 18)",
)
parser.add_argument(
    "--test", type=int, default=3, help="Number of test waves (default: 3)"
)
parser.add_argument(
    "--every",
    type=int,
    default=100,
    help="Record every n-th time step of the smooth and the test waves (default: 100)",
)
parser.add_argument(
    "-j", "--jobs", type=int, default=1, help="Simulations run at once (default: 1)"
)
args = parser.parse_args()

every = {"RECORD_FILE": "samples.bin", "RECORD_EVERY": args.every}
first = {"RECORD_FILE": "samples.bin", "RECORD_STEPS": 9}
waves = {}
for name, wave in draw_waves("smooth", 1, args.smooth).items():
    waves[name] = {**wave, **every}
for name, wave in draw_waves("test", 2, args.test).items():
    waves[name] = {**wave, **every}
for i, (name, wave) in enumerate(draw_waves("perturbed", 3, args.perturbed).items()):
    noise = {
        "WAVE_NOISE": NOISE_LEVELS[i % len(NOISE_LEVELS)],
        "WAVE_NOISE_SEED": i + 1,
    }
    waves[name] = {**wave, **noise, **first}

executable = os.path.abspath(args.executable)
os.makedirs(args.output, exist_ok=True)
with open(os.path.join(args.output, "waves.json"), "w") as file:
    json.dump(waves, file, indent=2)
with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
    results = {
        name: pool.submit(run, executable, os.path.join(args.output, name), wave)
        for name, wave in waves.items()
    }
failed = [name for name, result in results.items() if result.result() != 0]
print(f"{len(waves) - len(failed)} of {len(waves)} runs successful")
if failed:
    print("failed: " + ", ".join(failed))
    sys.exit(1)
