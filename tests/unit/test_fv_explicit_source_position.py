"""Unit tests for the position at which the kernels of
exahype2.api.fv.RusanovWithExplicitEuler evaluate the volumetric source"""

import re
import types

import exahype2.api
import pytest


def _time_step_kernel(dimensions, tmp_path):
    solver = exahype2.api.Solver("Probe", 2)
    solver.add_pde_term(exahype2.api.VolumetricSource(implementation="S[0] = x(0);"))
    solver.add_pde_term(exahype2.api.MaxEigenvalue(implementation="*lambdaMax = 1.0;"))
    solver.add_pde_term(exahype2.api.InitPointWisely(implementation="Q[0] = 0.0;"))
    scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 6)
    solver.numerical_scheme = scheme
    # Normally set once the scheme constructs its output for a project
    scheme.kernel_namespace = ["probe"]
    makefile = types.SimpleNamespace(
        add_h_file=lambda *a, **k: None,
        add_cpp_file=lambda *a, **k: None,
        add_mlir_file=lambda *a, **k: None,
    )
    peano_project = types.SimpleNamespace(
        temporary_directory=str(tmp_path),
        output=types.SimpleNamespace(makefile=makefile),
    )
    scheme._generator._RusanovWithExplicitEulerGenerator__create_time_step_functions(
        types.SimpleNamespace(_dimensions=dimensions), peano_project
    )
    kernels = tmp_path / "kernels"
    return "".join(
        path.read_text()
        for path in sorted(kernels.glob(f"Probe_rusanov{dimensions}d.c*"))
    )


@pytest.mark.parametrize("dimensions", [2, 3])
def test_volumetric_source_sees_the_centre_of_each_volume(dimensions, tmp_path):
    """!

    patchData.cellCentre is the centre of the whole patch. A source which
    depends on the position has to get the centre of the volume it is
    evaluated for, otherwise it is constant within each patch.

    """
    code = _time_step_kernel(dimensions, tmp_path)
    calls = [
        line
        for line in code.splitlines()
        if re.search(r"\bvolumetricSource\(&?input", line)
    ]
    assert calls, "the kernel does not call the volumetric source"
    for call in calls:
        assert "::exahype2::fv::getVolumeCentre(x[" in call, call.strip()
