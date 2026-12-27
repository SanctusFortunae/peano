# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Finite Volume solver whose patch update can be replaced by a neural network

Generates and builds one executable (2d Euler equations, Rusanov, explicit
Euler time stepping) which can record training data, run a trained network next
to the solver, or replace the solver by the network. The mode is chosen through
environment variables when the executable is launched.
See @ref benchmarks_exahype2_euler_learned_stepper.

"""
import argparse
import os

import exahype2.api
import peano4.api
import peano4.api.taskgraph.compiler.Compilers
from peano4.api.solversteps.ActionSet import ActionSet

HERE = os.path.dirname(os.path.abspath(__file__))
NAMESPACE = "::benchmarks::exahype2::euler::learned_stepper"
VOLUMES_PER_AXIS = 9  # hard-coded in the C++ files, too


class ApplyLearnedStepper(ActionSet):
    """!

    Hand the old patch (with halo) and the solver's new patch over to the C++ code

    The recorder comes first, i.e. it always sees the solver's update.

    """

    def __init__(self, solver):
        super(ApplyLearnedStepper, self).__init__(
            descend_invocation_order=1, parallel=False
        )
        self._solver = solver

    def get_action_set_name(self):
        return "ApplyLearnedStepper"

    def user_should_modify_template(self):
        return False

    def get_includes(self):
        return (
            self._solver._get_default_includes()
            + self._solver.user_solver_includes
            + """
#include "LearnedStepper.h"
#include "TrainingDataRecorder.h"
"""
        )

    def get_guard_of_operation(self, operation_name):
        if operation_name == ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
            return self._solver.grid_selector.createCellGuard()
        return "true"

    def get_body_of_operation(self, operation_name):
        if operation_name != ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
            return "\n"
        instance = f"repositories::{self._solver.get_name_of_global_instance()}"
        old_patch = f"fineGridCell{self._solver._patch_with_halo.name}.value"
        new_patch = f"fineGridCell{self._solver._patch.name}.value"
        return f"""
  const double timeStamp    = {instance}.getMinTimeStamp();
  const double timeStepSize = {instance}.getMinTimeStepSize();
  {NAMESPACE}::recordPatchUpdate({old_patch}, {new_patch}, timeStamp, timeStepSize, marker.h()(0));
  {NAMESPACE}::applyLearnedStepper(
    {old_patch}, {new_patch}, timeStamp, timeStepSize,
    {{marker.x()(0) - DomainOffset(0), marker.x()(1) - DomainOffset(1), marker.h()(0), DomainSize(0), PeriodicBC[0]}}
  );
"""


class RusanovWithLearnedStepper(exahype2.api.fv.RusanovWithExplicitEuler):
    """!

    Insert ApplyLearnedStepper after the solver's patch update

    See @ref page_exahype_programmers_guide_manipulate_solver_steps. The maximum
    eigenvalue and the face data are computed after the new step, i.e. they
    belong to the solution which the step leaves behind.

    """

    def construct_output(
        self, exahype2_project, peano_project, time_step, add_global_tasks=True
    ):
        super().construct_output(
            exahype2_project, peano_project, time_step, add_global_tasks
        )
        solver = self._solver
        for update_cell in time_step.find_tasks(
            exahype2.api.Solver.SolutionUpdateTaskTag
        ):
            if not update_cell.name.startswith(solver.name + "_"):
                continue
            task = peano4.api.taskgraph.Task(
                name=f"{solver.name}_Apply learned stepper",
                entity=peano4.api.taskgraph.Task.GridEntity.CELL,
            )
            task.use_cell(
                solver._patch_with_halo,
                peano4.api.taskgraph.Task.DataAccess.READ_AND_DISCARD,
            )
            task.use_cell(
                solver._patch, peano4.api.taskgraph.Task.DataAccess.READ_AND_WRITE
            )
            task.add_action_set(ApplyLearnedStepper(solver))
            time_step.insert_after(update_cell, task)


parser = argparse.ArgumentParser(
    description="ExaHyPE 2 benchmark with a learned Finite Volume update"
)
parser.add_argument(
    "--libtorch",
    required=True,
    help="Directory of LibTorch, i.e. the one which holds share/cmake/Torch",
)
parser.add_argument(
    "--output-directory",
    default="build",
    help="Directory the code is generated and built in (default: build)",
)
parser.add_argument(
    "--volume-size",
    type=float,
    default=0.001,
    help="Maximum volume size. 0.0075, 0.0025 and 0.001 yield 27, 81 and 243 volumes per axis (default: 0.001)",
)
parser.add_argument(
    "--end-time", type=float, default=0.05, help="Simulated time (default: 0.05)"
)
parser.add_argument(
    "--plot-interval",
    type=float,
    default=None,
    help="Time between plots (default: the end time, i.e. the initial and the final state)",
)
parser.add_argument(
    "--periodic",
    action="store_true",
    help="Use periodic boundary conditions instead of Dirichlet conditions with the exact solution",
)
parser.add_argument(
    "--compiler",
    choices=list(peano4.api.taskgraph.compiler.Compilers.COMPILERS),
    default="fusion",
    help="Task graph compiler (default: fusion)",
)
parser.add_argument(
    "-j",
    "--build-jobs",
    type=int,
    default=0,
    help="Number of parallel make jobs used to build; 0 or less uses all available cores (default: all cores)",
)
parser.add_argument(
    "-m",
    "--build-mode",
    default="release",
    choices=["release", "debug"],
    help="Peano build flavour to link against (default: release)",
)
parser.add_argument(
    "--peano-root",
    default=os.path.join(HERE, "..", "..", "..", ".."),
    help="Peano directory configured and built with CMake (default: the repository this script resides in)",
)
args = parser.parse_args()

libtorch = os.path.abspath(args.libtorch)
if not os.path.isdir(os.path.join(libtorch, "share", "cmake", "Torch")):
    parser.error(f"{libtorch} does not hold share/cmake/Torch")
os.makedirs(args.output_directory, exist_ok=True)

project = exahype2.api.Project(
    namespace=["benchmarks", "exahype2", "euler", "learned_stepper"],
    project_name="learned-stepper",
    directory=args.output_directory,
    executable="learned-stepper",
)

# The same name as in the smooth convergence test, i.e. the scripts there can
# read our output
solver = exahype2.api.Solver("EulerSmooth", {"rho": 1, "j": 2, "E": 1})
solver.add_user_solver_includes(
    """
#include <algorithm>
#include <cmath>
#include "TravellingWave.h"
"""
)
# The same formulae as in the smooth convergence test, i.e. both executables
# yield the same numbers
PRESSURE = """
      constexpr double gamma = 1.4;
      const double irho = 1.0 / Q[0];
      const double kineticEnergy = 0.5 * irho * Q[1] * Q[1] + 0.5 * irho * Q[2] * Q[2];
      const double p = (gamma - 1.0) * (Q[3] - kineticEnergy);
"""
solver.add_pde_term(
    exahype2.api.Flux(
        implementation=PRESSURE
        + """
      const double velocity = Q[1+normal] * irho;
      F[0] = Q[1+normal];
      F[1] = velocity * Q[1];
      F[2] = velocity * Q[2];
      F[1+normal] += p;
      F[3] = velocity * (Q[3] + p);
""",
        stateless=True,
    )
)
solver.add_pde_term(
    exahype2.api.MaxEigenvalue(
        implementation=PRESSURE
        + """
      const double c = std::sqrt(gamma * p * irho);
      const double u = Q[1+normal] * irho;
      lambdaMax[0] = std::max(std::abs(u + c), std::abs(u - c));
""",
        stateless=True,
    )
)
solver.add_pde_term(
    exahype2.api.InitPointWisely(
        implementation=f"      {NAMESPACE}::travellingWave(x(0), x(1), 0.0, true, Q);\n"
    )
)
if not args.periodic:
    solver.add_pde_term(
        exahype2.api.DirichletBoundaryConditions(
            implementation=f"      {NAMESPACE}::travellingWave(x(0), x(1), t, false, Q);\n"
        )
    )

solver.numerical_scheme = RusanovWithLearnedStepper(solver, VOLUMES_PER_AXIS)
solver.grid_construction = exahype2.api.fv.SetupSimulationOverRegularGrid(
    solver, volume_size=args.volume_size
)
solver.plotter = exahype2.api.fv.PlotAsVTKFile(
    solver,
    first_plot_time_stamp=0.0,
    time_in_between_plots=args.plot_interval
    if args.plot_interval is not None
    else args.end_time,
    plotter_precision=14,
)
project.add_solver(solver)

project.set_global_simulation_parameters(
    dimensions=2,
    offset=[-0.1, -0.1],
    size=[0.2, 0.2],
    min_end_time=args.end_time,
    max_end_time=args.end_time,
    periodic_BC=[args.periodic] * 3,
)
project.set_load_balancing(
    "toolbox::loadbalancing::strategies::SpreadOutOnceGridStagnates",
    "new ::exahype2::LoadBalancingConfiguration()",
)
project.compiler = peano4.api.taskgraph.compiler.Compilers.COMPILERS[args.compiler]
project.set_Peano4_installation(
    args.peano_root,
    peano4.api.output.CompileMode.RELEASE
    if args.build_mode == "release"
    else peano4.api.output.CompileMode.DEBUG,
)

peano4_project = project.generate_Peano4_project(
    verbosity=peano4.api.LoggerVerbosity.TEXT
)
makefile = peano4_project.output.makefile
sources = os.path.relpath(HERE, args.output_directory)
makefile.add_header_search_path(sources)
for name in ["TravellingWave", "TrainingDataRecorder", "LearnedStepper"]:
    makefile.add_cpp_file(os.path.join(sources, name + ".cpp"))
peano4_project.generate()

# The generated file does not know about LibTorch
with open(os.path.join(args.output_directory, "CMakeLists.txt"), "a") as cmake_file:
    cmake_file.write(
        f"""
find_package(Torch REQUIRED PATHS "{libtorch}" NO_DEFAULT_PATH)
target_link_libraries(learned-stepper PRIVATE ${{TORCH_LIBRARIES}})
"""
    )
peano4_project.build(make_clean_first=False, number_of_parallel_builds=args.build_jobs)
