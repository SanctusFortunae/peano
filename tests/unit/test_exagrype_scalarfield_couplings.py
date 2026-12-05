import pytest

import exahype2.api
import exagrype.api
from exahype2.api.Quantities import resolve_quantities

scalarfield = exagrype.api.scalarfield
Kernel = exahype2.api.rkfd4.CentralDifferencesWithRungeKutta.RightHandSideKernel


@pytest.mark.parametrize(
    "generator",
    [
        scalarfield.RungeKuttaFD4InnerAdditive,
        scalarfield.RungeKuttaFD4InnerMultiplicative,
    ],
)
def test_runge_kutta_inner_coupling_advects_what_ccz4_asks_for(generator):
    """!

    The generator creates the schemes of both solvers when it is assigned to
    the coupled solver. CCZ4 gets the lopsided advection of its
    advected_quantities() with its ADVECTION_VELOCITY, the scalar field the
    plain central differences.

    """
    coupled = scalarfield.CCZ4WithScalarField_InnerCoupling()
    coupled.numerical_scheme = generator(patch_size=9, rk_order=4)

    ccz4 = coupled.ccz4
    scheme = ccz4.numerical_scheme
    assert (
        scheme.right_hand_side_kernel == Kernel.CentralDifferencesWithLopsidedAdvection
    )
    assert scheme.advected_quantities == resolve_quantities(
        ccz4, ccz4.advected_quantities()
    )
    assert scheme.advection_velocity == resolve_quantities(
        ccz4, [ccz4.ADVECTION_VELOCITY]
    )
    assert (
        coupled.scalar_field.numerical_scheme.right_hand_side_kernel
        == Kernel.CentralDifferences
    )
