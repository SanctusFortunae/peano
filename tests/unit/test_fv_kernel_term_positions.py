"""Unit tests for the positions at which the Finite Volume kernels evaluate the
PDE terms, and for the volume size which they hand over. exahype2.api.fv.RusanovWithExplicitEuler uses dslhype2, while
exahype2.api.fv.RusanovWithOptimisticExplicitEuler uses dslhype."""

import re
import types

import exahype2.api
import pytest

TERMS = ["volumetricSource", "flux", "maxEigenvalue", "nonconservativeProduct"]


def _kernels(scheme_name, dimensions, tmp_path):
    solver = exahype2.api.Solver("Probe", 3)
    solver.add_pde_term(exahype2.api.VolumetricSource(implementation="S[0] = x(0);"))
    solver.add_pde_term(exahype2.api.Flux(implementation="F[0] = x(0);"))
    solver.add_pde_term(exahype2.api.MaxEigenvalue(implementation="*lambdaMax = x(0);"))
    solver.add_pde_term(
        exahype2.api.NonconservativeProduct(implementation="BTimesDeltaQ[0] = x(0);")
    )
    solver.add_pde_term(exahype2.api.InitPointWisely(implementation="Q[0] = 0.0;"))
    scheme = getattr(exahype2.api.fv, scheme_name)(solver, 6)
    solver.numerical_scheme = scheme
    # Normally set once the scheme constructs its output for a project
    scheme.kernel_namespace = ["probe"]
    if scheme_name == "RusanovWithExplicitEuler":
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
    else:
        scheme._RusanovWithOptimisticExplicitEuler__create_time_step_functions(
            str(tmp_path)
        )
    return "".join(
        path.read_text()
        for path in sorted(
            (tmp_path / "kernels").glob(f"Probe_rusanov{dimensions}d*.c*")
        )
    )


def _calls(code, term):
    """! Lines which evaluate a term for an entry of a block, e.g. flux(&input[a][..."""
    return [
        line.strip()
        for line in code.splitlines()
        if re.match(rf"\s*{term}\(&\w+\[\w\]\[", line)
    ]


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize(
    "scheme_name",
    ["RusanovWithExplicitEuler", "RusanovWithOptimisticExplicitEuler"],
)
def test_all_terms_see_the_centre_of_a_volume(scheme_name, dimensions, tmp_path):
    """!

    patchData.cellCentre is the centre of the whole patch. A term which depends
    on the position has to get the centre of the volume it is evaluated for,
    which might be a volume of the halo.

    """
    code = _kernels(scheme_name, dimensions, tmp_path)
    for term in TERMS:
        calls = _calls(code, term)
        assert calls, f"the kernels do not call {term}"
        if term == "nonconservativeProduct":
            continue  # evaluated on faces, see below
        for call in calls:
            assert "::exahype2::fv::getVolumeCentre(x[" in call, call


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize(
    "scheme_name",
    ["RusanovWithExplicitEuler", "RusanovWithOptimisticExplicitEuler"],
)
def test_nonconservative_product_sees_the_centre_of_the_face(
    scheme_name, dimensions, tmp_path
):
    """!

    The Finite Volumes evaluate the nonconservative product on the faces. It
    has to get the centre of the face, which has the normal of the call. The
    index of the volume right of the face is not shifted.

    """
    code = _kernels(scheme_name, dimensions, tmp_path)
    calls = _calls(code, "nonconservativeProduct")
    assert calls
    normals = set()
    for call in calls:
        normal = int(re.search(r"dt\[\w\], (\d), &", call).group(1))
        centre = re.search(
            r"::exahype2::fv::getCentreOfFaceWithinPatch\(x\[\w\], h\[\w\], \w+, (\d), "
            r"[\w:]+Vector<\d, ?int>\(?\{(.*?)\}\)?\), ",
            call,
        )
        assert centre, call
        assert int(centre.group(1)) == normal, call
        components = [component.strip() for component in centre.group(2).split(",")]
        assert len(components) == dimensions, call
        assert not any(re.search(r"(\+ -1|- 1)\)*$", c) for c in components), call
        normals.add(normal)
    assert normals == set(range(dimensions))


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize(
    "scheme_name",
    ["RusanovWithExplicitEuler", "RusanovWithOptimisticExplicitEuler"],
)
def test_nonconservative_product_gets_the_volume_size(
    scheme_name, dimensions, tmp_path
):
    """!

    patchData.cellSize is the size of the whole patch. The nonconservative
    product has to get the size of a volume.

    """
    calls = _calls(
        _kernels(scheme_name, dimensions, tmp_path), "nonconservativeProduct"
    )
    assert calls
    for call in calls:
        assert re.search(
            r"\}\)?\), ::exahype2::fv::getVolumeSize\(h\[\w\], \w+\), t\[", call
        ), call
