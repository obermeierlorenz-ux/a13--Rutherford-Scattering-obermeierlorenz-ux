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
            theta_single)

def run_energy_ensemble(
        E,
        rng,
        n_samples,
        dt=0.01,
        batch_size=5000
    ):

    x0_values = rng.uniform(-50.0, 50.0, n_samples)

    collected = {
        'x0': [],
        'final_x': [],
        'final_y': [],
        'final_vx': [],
        'final_vy': [],
        'r_min': [],
        'theta_det_deg': []
    }


    for start in range(0, n_samples,batch_size):
        stop = min(start + batch_size, n_samples)

        batch = integrate_ensemble(
            x0_values[start:stop],
            E,
            dt
        )

        for key in collected:
            collected[key].append(batch[key])


        print(f'E = {E}: {stop} / {n_samples} trajectories completed')

    for key in collected:
        collected[key] = np.concatenate(collected[key])

    return collected

def run_all_ensembles(rng, n_samples, dt=0.01):

    energies = [0.75, 1.25, 5.0]
    ensembles = { }

    for E in energies:
        ensembles[E] = run_energy_ensemble(
            E,
            rng,
            n_samples,
            dt
        )

    return ensembles



def print_ensemble_summary(ensembles):

    print()
    print('Ensemble summary')
    print('E | samples | backscatter count | backscatter fraction | penetration count | penetration fraction')
    print('-' * 100)

    for E, data in ensembles.items():

        sample_count = len(data['x0'])

        backscatter_count = np.count_nonzero(
            np.abs(data['theta_det_deg']) > 90.0
        )

        penetration_count = np.count_nonzero(
            data['r_min'] < 1.0
        )

        print(
            f'{E:4.2f} | '
            f'{sample_count:7d} | '
            f'{backscatter_count:17d} | '
            f'{backscatter_count / sample_count:20.5f} | '
            f'{penetration_count:17d} | '
            f'{penetration_count / sample_count:18.5f}'
        )

def save_ensembles(ensembles, filename='ensemble_results.npz'):

    saved_data = {}

    for E, data in ensembles.items():
        prefix = f'E{E:.2f}'.replace('.', '_')

        for key, values in data.items():
            saved_data[f'{prefix}_{key}'] = values

    np.savez_compressed(filename, **saved_data)


def load_ensembles(filename='ensemble_results.npz'):

    energies = [0.75, 1.25, 5.0]
    keys = [
        'x0',
        'final_x',
        'final_y',
        'final_vx',
        'final_vy',
        'r_min',
        'theta_det_deg'
    ]

    ensembles = {}

    with np.load(filename) as saved_data:
        for E in energies:
            prefix = f'E{E:.2f}'.replace('.', '_')

            ensembles[E] = {
                key: saved_data[f'{prefix}_{key}']
                for key in keys
            }

    return ensembles

if __name__ == '__main__':
    batch_validation()

    rng = np.random.default_rng(44)

    ensembles = run_all_ensembles(
        rng,
        n_samples=100_000,
        dt=0.01
    )

    print_ensemble_summary(ensembles)
    save_ensembles(ensembles)