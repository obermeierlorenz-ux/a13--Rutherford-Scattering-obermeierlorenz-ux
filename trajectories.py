import numpy as np
from model import force
from scattering import initial_speed, integrate_trajectory 
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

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

def head_on_timestep_study():

    L=100.0
    energies = [0.75, 1.25, 5.0]
    dt_values = [0.04, 0.02, 0.01]

    print()
    print('Head-on timestep study')
    print('E | dt | r_min | theta_det | max relative energy error')
    print('-' * 65)

    for E in energies:

        for dt in dt_values:

            v0 = initial_speed(0.0, E, L)

            result = integrate_trajectory(
                0.0, -L,
                0.0, v0,
                dt
            )

            print(
                f'{E:4.2f} | '
                f'{dt:4.2f} | '
                f'{result["r_min"]:7.5f} | '
                f'{result["theta_det_deg"]:9.3f} | '
                f'{result["max_relative_energy_error"]:.3e}'
            )


def symmetry_test(dt=0.01, x0=1.0):
    L = 100.0
    energies = [0.75, 1.25, 5.0]

    print()
    print('Left-right symmetry test')
    print('E | theta(x0) | theta(-x0) | r_min(x0) | r_min(-x0)')
    print('-' * 70)

    for E in energies:
        v0 = initial_speed(x0, E, L)

        result_right = integrate_trajectory(
            x0, -L, 0.0, v0, dt
        )

        result_left = integrate_trajectory(
            -x0, -L, 0.0, v0, dt
        )

        print(
            f'{E:4.2f} | '
            f'{result_right["theta_det_deg"]:9.3f} | '
            f'{result_left["theta_det_deg"]:10.3f} | '
            f'{result_right["r_min"]:9.5f} | '
            f'{result_left["r_min"]:10.5f}'
        )

def run_representative_trajectories(dt=0.01):
    L = 100.0
    x0_values = [-2.0, -1.0, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]
    energies = [0.75, 1.25, 5.0]

    runs = []

    print()
    print('Representative trajectories')
    print('E | x0 | final x | final y | final vx | final vy | r_min | theta | energy error')
    print('-' * 105)

    for E in energies:
        for x0 in x0_values:
            v0 = initial_speed(x0, E, L)

            result = integrate_trajectory(
                x0, -L, 0.0, v0, dt
            )

            xf, yf = result['final_position']
            vxf, vyf = result['final_velocity']

            runs.append({
                'energy': E,
                'x0': x0,
                'result': result
            })

            print(
                f'{E:4.2f} | {x0:5.2f} | '
                f'{xf:7.2f} | {yf:7.2f} | '
                f'{vxf:8.3f} | {vyf:8.3f} | '
                f'{result["r_min"]:5.3f} | '
                f'{result["theta_det_deg"]:7.2f} | '
                f'{result["max_relative_energy_error"]:.2e}'
            )

    return runs

def plot_representative_trajectories(runs):

    colors = {
        0.75: 'tab:blue',
        1.25: 'tab:orange',
        5.0: 'tab:green'
    }

    plt.figure(figsize=(7, 7))
    plotted_energies = set()

    for run in runs:
        E = run['energy']
        positions = run['result']['positions']

        label = None
        if E not in plotted_energies:
            label = f'E = {E}'
            plotted_energies.add(E)

        plt.plot(
            positions[:, 0],
            positions[:, 1],
            color=colors[E],
            linewidth=1.2,
            label=label
        )

    nucleus = Circle(
        (0, 0),
        radius=1.0,
        fill=False,
        color='black',
        linewidth=2,
        label='Nuclear boundary'
    )

    plt.gca().add_patch(nucleus)

    plt.annotate(
        'incoming direction',
        xy=(-4.3, -2.8),
        xytext=(-4.3, -4.3),
        arrowprops={'arrowstyle': '->', 'color': 'black'},
        ha='center'
    )

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.gca().set_aspect('equal')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Representative Rutherford-Scattering Trajectories')
    plt.grid()
    plt.legend()
    plt.tight_layout()

    plt.savefig('representative_trajectories.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    check_force()
    head_on_test()
    head_on_timestep_study()
    symmetry_test()
    representative_runs = run_representative_trajectories()
    plot_representative_trajectories(representative_runs)