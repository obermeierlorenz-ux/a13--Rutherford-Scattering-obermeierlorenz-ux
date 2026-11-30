import numpy as np
from scattering import (
    initial_speed,
    integrate_trajectory,
    integrate_ensemble
)
import matplotlib.pyplot as plt
import argparse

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

def plot_incoming_positions(ensembles):

    bins = np.linspace(-50.0, 50.0, 51)

    plt.figure(figsize=(8, 5))

    for E, data in ensembles.items():
        plt.hist(
            data['x0'],
            bins=bins,
            histtype='step',
            linewidth=1.5,
            label=f'E = {E}'
        )

    plt.xlabel('Incoming position $x_0$')
    plt.ylabel('Count')
    plt.title('Sampled Incoming Positions')
    plt.grid()
    plt.legend()
    plt.tight_layout()

    plt.savefig('incoming_positions_histogram.png', dpi=300)
    plt.show()

def plot_scattering_angle_histogram(ensembles):

    bins = np.linspace(-180.0, 180.0, 73)

    plt.figure(figsize=(8, 5))

    for E, data in ensembles.items():
        plt.hist(
            data['theta_det_deg'],
            bins=bins,
            histtype='step',
            linewidth=1.5,
            label=f'E = {E}'
        )

    plt.xlim(-180, 180)
    plt.yscale('log')

    plt.xlabel('Detector angle $\\theta_{det}$ (degrees)')
    plt.ylabel('Count (log scale)')
    plt.title('Detector-Angle Distributions')
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig('scattering_angle_histogram.png', dpi=300)
    plt.show()

def plot_closest_approach_histograms(ensembles):

    energies = [0.75, 1.25, 5.0]

    maximum_r_min = max(
        np.max(ensembles[E]['r_min'])
        for E in energies
    )

    r_upper = np.ceil(maximum_r_min)

    x_bins_full = np.linspace(-50.0, 50.0, 201)
    r_bins_full = np.linspace(0.0, r_upper, 201)

    full_histograms = []

    for E in energies:
        histogram, _, _ = np.histogram2d(
            ensembles[E]['x0'],
            ensembles[E]['r_min'],
            bins=[x_bins_full, r_bins_full]
        )
        full_histograms.append(histogram)

    vmax_full = max(np.max(histogram) for histogram in full_histograms)

    fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4.5),
    constrained_layout=True
)

    for axis, E, histogram in zip(axes, energies, full_histograms):
        image = axis.pcolormesh(
            x_bins_full,
            r_bins_full,
            histogram.T,
            shading='auto',
            cmap='viridis',
            vmin=0,
            vmax=vmax_full
        )

        axis.axhline(
            1.0,
            color='red',
            linestyle='--',
            label='$r_{min} = R$'
        )

        axis.set_title(f'E = {E}')
        axis.set_xlabel('Incoming position $x_0$')
        axis.set_ylabel('Closest approach $r_{min}$')
        axis.legend()

    fig.colorbar(image, ax=axes, label='Count')
    fig.suptitle('Closest Approach versus Incoming Position')


    fig.savefig('closest_approach_full.png', dpi=300)
    plt.show()

    x_bins_zoom = np.linspace(-5.0, 5.0, 201)
    r_bins_zoom = np.linspace(0.0, 5.0, 201)

    zoom_histograms = []

    for E in energies:
        histogram, _, _ = np.histogram2d(
            ensembles[E]['x0'],
            ensembles[E]['r_min'],
            bins=[x_bins_zoom, r_bins_zoom]
        )
        zoom_histograms.append(histogram)

    vmax_zoom = max(np.max(histogram) for histogram in zoom_histograms)

    fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4.5),
    constrained_layout=True
)

    for axis, E, histogram in zip(axes, energies, zoom_histograms):
        image = axis.pcolormesh(
            x_bins_zoom,
            r_bins_zoom,
            histogram.T,
            shading='auto',
            cmap='viridis',
            vmin=0,
            vmax=vmax_zoom
        )

        axis.axhline(
            1.0,
            color='red',
            linestyle='--',
            label='$r_{min} = R$'
        )

        axis.set_title(f'E = {E}')
        axis.set_xlabel('Incoming position $x_0$')
        axis.set_ylabel('Closest approach $r_{min}$')
        axis.legend()

    fig.colorbar(image, ax=axes, label='Count')
    fig.suptitle('Closest Approach near the Nuclear Boundary')
    fig.savefig('closest_approach_zoom.png', dpi=300)
    plt.show()

def plot_angle_vs_incoming_position(ensembles):

    energies = [0.75, 1.25, 5.0]

    x_bins_full = np.linspace(-50.0, 50.0, 201)
    theta_bins = np.linspace(-180.0, 180.0, 181)

    full_histograms = []

    for E in energies:
        histogram, _, _ = np.histogram2d(
            ensembles[E]['x0'],
            ensembles[E]['theta_det_deg'],
            bins=[x_bins_full, theta_bins]
        )
        full_histograms.append(histogram)

    vmax_full = max(np.max(histogram) for histogram in full_histograms)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.5),
        constrained_layout=True
    )

    for axis, E, histogram in zip(axes, energies, full_histograms):
        image = axis.pcolormesh(
            x_bins_full,
            theta_bins,
            histogram.T,
            shading='auto',
            cmap='viridis',
            vmin=0,
            vmax=vmax_full
        )

        axis.axhline(90, color='red', linestyle='--', linewidth=1)
        axis.axhline(-90, color='red', linestyle='--', linewidth=1)

        axis.set_title(f'E = {E}')
        axis.set_xlabel('Incoming position $x_0$')
        axis.set_ylabel('Detector angle $\\theta_{det}$ (degrees)')

    fig.colorbar(image, ax=axes, label='Count')
    fig.suptitle('Detector Angle versus Incoming Position')
    fig.savefig('detector_angle_full.png', dpi=300)
    plt.show()

    x_bins_zoom = np.linspace(-5.0, 5.0, 201)

    zoom_histograms = []

    for E in energies:
        histogram, _, _ = np.histogram2d(
            ensembles[E]['x0'],
            ensembles[E]['theta_det_deg'],
            bins=[x_bins_zoom, theta_bins]
        )
        zoom_histograms.append(histogram)

    vmax_zoom = max(np.max(histogram) for histogram in zoom_histograms)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.5),
        constrained_layout=True
    )

    for axis, E, histogram in zip(axes, energies, zoom_histograms):
        image = axis.pcolormesh(
            x_bins_zoom,
            theta_bins,
            histogram.T,
            shading='auto',
            cmap='viridis',
            vmin=0,
            vmax=vmax_zoom
        )

        axis.axhline(90, color='red', linestyle='--', linewidth=1)
        axis.axhline( -90, color='red', linestyle='--', linewidth=1)

        axis.set_title(f'E = {E}')
        axis.set_xlabel('Incoming position $x_0$')
        axis.set_ylabel('Detector angle $\\theta_{det}$ (degrees)')

    fig.colorbar(image, ax=axes, label='Count')
    fig.suptitle('Detector Angle near Central Incoming Positions')
    fig.savefig('detector_angle_zoom.png', dpi=300)
    plt.show()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--load',
        action='store_true',
        help='Load saved ensemble data instead of rerunning simulations.'
    )

    args = parser.parse_args()

    if args.load:
        ensembles = load_ensembles()
    else:
        batch_validation()

        rng = np.random.default_rng(44)

        ensembles = run_all_ensembles(
            rng,
            n_samples=100_000,
            dt=0.01
        )

        save_ensembles(ensembles)

    print_ensemble_summary(ensembles)

    plot_incoming_positions(ensembles)
    plot_scattering_angle_histogram(ensembles)
    plot_closest_approach_histograms(ensembles)
    plot_angle_vs_incoming_position(ensembles)