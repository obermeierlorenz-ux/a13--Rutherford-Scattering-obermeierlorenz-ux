import numpy as np
from model import force

def check_force(kappa=1, R=1.0):

    Fx_origin, Fy_origin = force (0.0, 0.0, kappa, R)

    inside_boundary_x = kappa / R**3 * R
    outside_boundary_x = kappa / R**3 * R

    Fx_boundary, Fy_boundary = force(R, 0.0, kappa, R)

    print('Force at origin:', Fx_origin, Fy_origin)
    print('Interior x-force at r = R:', inside_boundary_x)
    print('Exterior x-force at r = R:', outside_boundary_x)
    print('Computed force at (R, 0):', Fx_boundary, Fy_boundary)

# automatische test, testet ob die werte wirklich gleich sind
    assert np.isclose(Fx_origin, 0.0)
    assert np.isclose(Fy_origin, 0.0)
    assert np.isclose(inside_boundary_x, outside_boundary_x)
    assert np.isclose(Fx_boundary, inside_boundary_x)


if __name__ == '__main__':
    check_force()