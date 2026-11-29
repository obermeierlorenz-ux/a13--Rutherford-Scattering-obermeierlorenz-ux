import numpy as np
from model import force
from scattering import initial_speed, integrate_trajectory 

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

def head_on_test(dt=0.02):
    L = 100.0
    energies = [0.75, 1.25, 5.0]

    print()
    print('Head-on test')

    for E in energies:

        v0 = initial_speed(0.0, E, L)

        result = integrate_trajectory(0.0, -L,
                                      0.0, v0, dt)

        print()
        print(f'E = {E}')
        print(f'r_min = {result["r_min"]:.6f}')
        print(f'theta_det = {result["theta_det_deg"]:.3f} degrees')
        print(
            'max relative energy error = '
            f'{result["max_relative_energy_error"]:.3e}'
        )
        

if __name__ == '__main__':
    check_force()
    head_on_test()