import numpy as np
from scattering import (
    initial_speed,
    integrate_trajectory,
    integrate_ensemble
)


def batch_validation(dt=0.01):
    L = 100.0
    x0_values = np.array([-1.0, -0.25, 0.0, 0.25, 1.0])
    energies = [0.75, 1.25, 5.0]

    print('Batch-integrator validation')
    print('E | largest r_min difference | largest angle difference')
    print('-' * 62)

    for E in energies:
        batch_result = integrate_ensemble(x0_values, E, dt)

        r_min_single = []
        theta_single = []

        for x0 in x0_values:
            v0 = initial_speed(x0, E, L)

            result = integrate_trajectory(
                x0, -L, 0.0, v0, dt
            )

            r_min_single.append(result['r_min'])
            theta_single.append(result['theta_det_deg'])

        r_min_single = np.array(r_min_single)
        theta_single = np.array(theta_single)

        r_difference = np.max(
            np.abs(batch_result['r_min'] - r_min_single)
        )

        theta_difference = np.max(
            np.abs(batch_result['theta_det_deg'] - theta_single)
        )

        print(
            f'{E:4.2f} | '
            f'{r_difference:24.3e} | '
            f'{theta_difference:23.3e}'
        )

        assert np.allclose(batch_result['r_min'], r_min_single)
        assert np.allclose(
            batch_result['theta_det_deg'],
            theta_single
        )


if __name__ == '__main__':
    batch_validation()