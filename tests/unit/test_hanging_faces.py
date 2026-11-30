"""Hanging faces on adaptive meshes: the toolbox action sets
(toolbox.blockstructured.api.InterpolateHangingFaces,
toolbox.blockstructured.api.RestrictHangingFaces) and how the Finite
Volume scheme uses them."""

import types

import pytest

import peano4.api
import peano4.api.datamodel
import peano4.api.solversteps
import peano4.api.taskgraph
import exahype2.api
import toolbox.blockstructured.api

ActionSet = peano4.api.solversteps.ActionSet
Interpolate = toolbox.blockstructured.api.InterpolateHangingFaces
Restrict = toolbox.blockstructured.api.RestrictHangingFaces


def _face_patch():
    return peano4.api.datamodel.Patch((2, 9, 9), 4, "QFace")


def test_interpolation_defaults_to_linear_in_create_hanging_face():
    action_set = Interpolate(_face_patch())
    body = action_set.get_body_of_operation(ActionSet.OPERATION_CREATE_HANGING_FACE)
    assert "interpolateHaloLayer_AoS_linear_with_constant_extrapolation(" in body
    assert "coarseGridFacesQFace(marker.getSelectedFaceNumber()).value" in body
    assert "fineGridFaceQFace.value" in body
    for operation in [
        ActionSet.OPERATION_DESTROY_HANGING_FACE,
        ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME,
        ActionSet.OPERATION_CREATE_CELL,
    ]:
        assert action_set.get_body_of_operation(operation) == ""


def test_piecewise_constant_interpolation():
    action_set = Interpolate(_face_patch(), Interpolate.Scheme.PiecewiseConstant)
    body = action_set.get_body_of_operation(ActionSet.OPERATION_CREATE_HANGING_FACE)
    assert "interpolateHaloLayer_AoS_piecewise_constant(" in body


def test_averaging_restricts_in_destroy_hanging_face_and_does_not_clear_faces():
    action_set = Restrict(_face_patch(), clear_guard="myClearGuard")
    body = action_set.get_body_of_operation(ActionSet.OPERATION_DESTROY_HANGING_FACE)
    assert "restrictInnerHalfOfHaloLayer_AoS_averaging(" in body
    assert "coarseGridFacesQFace(marker.getSelectedFaceNumber()).value" in body
    assert action_set.get_body_of_operation(ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME) == ""


def test_clearing_action_set_clears_faces_in_touch_face_first_time():
    action_set = toolbox.blockstructured.api.ClearFaceProjections.ClearFaceProjections(
        Restrict(_face_patch(), clear_guard="myClearGuard")
    )
    clear = action_set.get_body_of_operation(ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME)
    assert "clearHaloLayerAoS(" in clear
    assert "fineGridFaceQFace.value" in clear
    assert (
        action_set.get_guard_of_operation(ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME)
        == "myClearGuard"
    )
    assert action_set.get_body_of_operation(ActionSet.OPERATION_DESTROY_HANGING_FACE) == ""


def test_injection_does_not_clear_faces():
    action_set = Restrict(_face_patch(), Restrict.Scheme.Inject)
    body = action_set.get_body_of_operation(ActionSet.OPERATION_DESTROY_HANGING_FACE)
    assert "restrictInnerHalfOfHaloLayer_AoS_inject(" in body
    assert (
        action_set.get_body_of_operation(ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME)
        == ""
    )


def _graphs(tmp_path, **scheme_arguments):
    solver = exahype2.api.Solver("Probe", 4)
    solver.add_pde_term(exahype2.api.Flux(implementation=""))
    solver.add_pde_term(exahype2.api.MaxEigenvalue(implementation=""))
    solver.add_pde_term(exahype2.api.InitPointWisely(implementation=""))
    solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(
        solver, 9, **scheme_arguments
    )
    solver.grid_construction = exahype2.api.fv.SetupSimulationOverRegularGrid(
        solver, volume_size=0.1
    )
    exahype2_project = exahype2.api.Project(
        ["probe"], "probe", "probe", directory=str(tmp_path)
    )
    exahype2_project.set_global_simulation_parameters(
        dimensions=2,
        offset=[0.0, 0.0],
        size=[1.0, 1.0],
        min_end_time=1.0,
        periodic_BC=[True, True, True],
    )
    peano_project = peano4.api.Project(["probe"], "probe", str(tmp_path))
    graphs = [peano4.api.taskgraph.Graph() for _ in range(4)]
    solver.generate_solver_realisation(exahype2_project, peano_project, *graphs)
    return solver, [{task.name: task for task in graph.tasks} for graph in graphs[:2]]


def _action_sets_of_type(task, action_set_type):
    return [a for a in task.action_sets if isinstance(a, action_set_type)]


def test_reconstruction_interpolates_before_it_reconstructs_and_restricts_projection(
    tmp_path,
):
    solver, (setup, time_step) = _graphs(tmp_path)
    (interpolation,) = _action_sets_of_type(
        time_step["Probe_Reconstruct"], Interpolate
    )
    # Interpolation is no task of its own: it acts before the reconstruction
    assert "Probe_Interpolate hanging faces" not in time_step
    actions = time_step["Probe_Reconstruct"].action_sets
    assert actions.index(interpolation) < min(
        i for i, a in enumerate(actions) if type(a).__name__ == "ReconstructPatchWithHalo"
    )
    assert interpolation.scheme == Interpolate.Scheme.Linear
    assert interpolation.d["FACE_NAME"] == solver._patch_overlap_current_time_step.name
    assert "Probe_Restrict on hanging faces" not in time_step
    (restriction,) = _action_sets_of_type(
        time_step["Probe_Project on faces"], Restrict
    )
    assert restriction.scheme == Restrict.Scheme.Averaging
    assert restriction.d["FACE_NAME"] == solver._patch_overlap_update.name
    (setup_restriction,) = _action_sets_of_type(
        setup["Probe Project on faces"], Restrict
    )
    assert setup_restriction.d["FACE_NAME"] == solver._patch_overlap_update.name


def test_schemes_are_configurable(tmp_path):
    _, (setup, time_step) = _graphs(
        tmp_path,
        interpolation=Interpolate.Scheme.PiecewiseConstant,
        restriction=Restrict.Scheme.Inject,
    )
    (interpolation,) = _action_sets_of_type(
        time_step["Probe_Reconstruct"], Interpolate
    )
    assert interpolation.scheme == Interpolate.Scheme.PiecewiseConstant
    for task in [
        time_step["Probe_Project on faces"],
        setup["Probe Project on faces"],
    ]:
        (restriction,) = _action_sets_of_type(task, Restrict)
        assert restriction.scheme == Restrict.Scheme.Inject


def test_projection_hosts_the_restriction_and_the_roll_over(tmp_path):
    # The roll over copies the update, which lives within one traversal only
    # (src/exahype2/api/fv/adrs/0003-roll-over-is-part-of-the-projection.md).
    # The restriction precedes the roll over, as the roll over has to copy the
    # restricted data
    _, (_, time_step) = _graphs(tmp_path)
    projection = time_step["Probe_Project on faces"]
    assert "Probe_Restrict on hanging faces" not in time_step
    assert "Probe_Roll over faces" not in time_step
    assert [type(a).__name__ for a in projection.action_sets] == [
        "ProjectPatchOntoFaces",
        "RestrictHangingFaces",
        "RollOverUpdatedFace",
    ]


def _projection_graph(averaging=True):
    import peano4.api.taskgraph

    patch = _face_patch()
    update = peano4.api.taskgraph.Task(name="Update", entity=peano4.api.taskgraph.Task.GridEntity.CELL)
    other = peano4.api.taskgraph.Task(name="Other", entity=peano4.api.taskgraph.Task.GridEntity.CELL)
    update.add_dependency(other)
    projection = peano4.api.taskgraph.Task(name="Project", entity=peano4.api.taskgraph.Task.GridEntity.CELL)
    projection.add_dependency(update)
    projection.use_face(patch, peano4.api.taskgraph.Task.DataAccess.TEMPORARY)
    scheme = None if averaging else Restrict.Scheme.Inject
    projection.add_action_set(Restrict(patch, scheme))
    graph = peano4.api.taskgraph.Graph()
    for task in (other, update, projection):
        graph.add_task(task)
    return graph, other, update, projection, patch


def test_clearing_is_part_of_the_projection_task():
    # The face data are TEMPORARY: Only the action sets of one task are
    # guaranteed to share a mesh traversal
    module = toolbox.blockstructured.api.ClearFaceProjections
    graph, other, update, projection, patch = _projection_graph()
    assert module.add_clearing_action_sets(graph) == [projection]
    assert graph.tasks == [other, update, projection]
    assert projection.dependencies == [update]
    # The order is part of the data dependencies: The task graph assembly lets
    # a task wait only for the face tasks of earlier action sets
    assert [type(a) for a in projection.action_sets] == [module.ClearFaceProjections, Restrict]
    # A second call adds nothing
    assert module.add_clearing_action_sets(graph) == []
    assert len(projection.action_sets) == 2


def test_injection_needs_no_clearing():
    graph, other, update, projection, patch = _projection_graph(averaging=False)
    assert toolbox.blockstructured.api.ClearFaceProjections.add_clearing_action_sets(graph) == []
    assert [type(a) for a in projection.action_sets] == [Restrict]


# The optimistic Finite Volumes do not restrict onto hanging faces, i.e. they clear nothing
@pytest.mark.parametrize("scheme", ["fv", "rkfd4"])
def test_clearing_precedes_projection_and_restriction_in_every_step(scheme, tmp_path):
    # The compiled steps sort their action sets, so we check the outcome
    from peano4.api.taskgraph.compiler import Sequential

    module = toolbox.blockstructured.api.ClearFaceProjections
    solver = exahype2.api.Solver("Probe", 2)
    solver.add_pde_term(exahype2.api.Flux(implementation=""))
    solver.add_pde_term(exahype2.api.MaxEigenvalue(implementation="*lambdaMax = 1.0;"))
    solver.add_pde_term(exahype2.api.InitPointWisely(implementation=""))
    if scheme == "rkfd4":
        solver.numerical_scheme = exahype2.api.rkfd4.CentralDifferencesWithRungeKutta(
            solver, patch_size=4, rk_order=2
        )
        solver.grid_construction = exahype2.api.rkfd4.SetupSimulationOverRegularGrid(solver, 0.1)
    else:
        solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 4)
        solver.grid_construction = exahype2.api.fv.SetupSimulationOverRegularGrid(solver, 0.1)
    exahype2_project = types.SimpleNamespace(periodic_BC=[True, True, True], _dimensions=2)
    peano_project = peano4.api.Project(["probe"], "probe", directory=str(tmp_path))
    setup = peano4.api.taskgraph.Graph()
    time_step = peano4.api.taskgraph.Graph()
    solver.grid_construction.construct_output(exahype2_project, peano_project, setup)
    solver.numerical_scheme.construct_output(exahype2_project, peano_project, time_step)
    checked = 0
    for graph, name in [(setup, "Setup"), (time_step, "TimeStep")]:
        module.add_clearing_action_sets(graph)
        for step in Sequential.translate(graph, name, peano_project):
            names = [type(a).__name__ for a in step.action_sets]
            if "ClearFaceProjections" not in names:
                continue
            last_clearing = max(i for i, n in enumerate(names) if n == "ClearFaceProjections")
            writers = [
                i for i, n in enumerate(names)
                if n == "RestrictHangingFaces" or n.startswith("ProjectPatch") or n.startswith("RollOver")
            ]
            assert writers and last_clearing < min(writers), (step.name, names)
            checked += 1
    assert checked >= 2
