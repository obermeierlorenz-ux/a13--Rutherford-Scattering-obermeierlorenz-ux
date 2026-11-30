import numpy as np
from model import force , potential_energy

def initial_speed(x0, E,
                 L=100.0,
                 m=1.0,
                 kappa=1.0,
                 R=1.0):

    if E <=0:
        raise ValueError('E must be positive.')

    if L <= 0:
        raise ValueError('L must be positive.')

    U_initial = potential_energy(x0, -L, kappa, R)

    kinetic_energy = E - U_initial

    if np.any(kinetic_energy <= 0):
        raise ValueError('Total energy must be greater than teh initial potential energy')

    return np.sqrt(2 * kinetic_energy / m)


def total_energy(x, y, vx, vy,
                 m = 1.0,
                 kappa = 1.0,
                 R=1.0):

    kinetic = 0.5 * m* (vx **2 + vy**2)
    potential = potential_energy(x, y, kappa, R)

    return kinetic + potential

def detector_angle(x_final ,y_final):

    angle_rad= np.arctan2(x_final, y_final)

    return np.degrees(angle_rad)

def integrate_trajectory(x0, y0, vx0, vy0,
                         dt,
                         r_det = 500.0,
                         m=1.0,
                         kappa=1.0,
                         R=1.0,
                         max_steps=1_000_000):

    if dt <= 0:
        raise ValueError('dt must be positive')

    if r_det <= 0:
        raise ValueError('r_det must be postive.')

    x = float(x0)
    y = float(y0)
    vx = float(vx0)
    vy = float(vy0)

    Fx, Fy = force(x, y, kappa, R)
    ax= Fx / m
    ay = Fy / m
    positions = [[x, y]]
    velocities = [[vx, vy]]

    r_min = np.hypot(x,y)

    energy_initial = total_energy(x, y, vx, vy,
                                  m, kappa, R)

    max_relative_energy_error = 0.0

    for step in range(max_steps):
        x_new = x + vx*dt +0.5 * ax * dt**2
        y_new = y + vy*dt +0.5 * ay * dt**2

        Fx_new, Fy_new = force(x_new, y_new, kappa, R)
        ax_new= Fx_new / m
        ay_new = Fy_new / m
        vx_new = vx + 0.5 * (ax + ax_new) * dt
        vy_new = vy + 0.5 * (ay + ay_new) * dt

        x = x_new
        y = y_new
        vx = vx_new
        vy = vy_new
        ax = ax_new
        ay = ay_new

        positions.append([x, y])
        velocities.append([vx, vy])

        r = np.hypot(x, y)
        r_min = min(r_min, r)

        energy = total_energy(x, y, vx, vy,
                              m, kappa, R)

        relative_energy_error = abs((energy - energy_initial) / energy_initial)

        max_relative_energy_error = max(max_relative_energy_error, 
                                        relative_energy_error)

        if r>= r_det:
            break

    else:
        raise RuntimeError('Detecto radius was not reached')

    energy_final = total_energy(x, y, vx, vy,
                                m, kappa, R)

    theta_det_deg = detector_angle(x, y)
    return {'positions':np.array(positions),
            'velocities': np.array(velocities),
            'r_min': r_min,
            'steps': step +1,
            'final_position': np.array([x, y]),
            'final_velocity': np.array([vx, vy]),
            'initial_energy': energy_initial,
            'final_energy': energy_final,
            'max_relative_energy_error': max_relative_energy_error,
            'theta_det_deg': theta_det_deg,}

def integrate_ensemble(
        x0_values,
        E,
        dt,
        y0=-100.0,
        r_det=500.0,
        m=1.0,
        kappa=1.0,
        R=1.0,
        max_steps=1_000_000
    ):

    x0_values = np.asarray(x0_values, dtype=float)

    if x0_values.ndim != 1:
        raise ValueError('x0_values must be a one-dimensional array.')

    if dt <= 0:
        raise ValueError('dt must be positive.')

    x = x0_values.copy()
    y = np.full(len(x), y0)

    vx = np.zeros(len(x))
    vy = initial_speed(
        x0_values,
        E,
        L=abs(y0),
        m=m,
        kappa=kappa,
        R=R
    )

    Fx, Fy = force(x, y, kappa, R)
    ax = Fx / m
    ay = Fy / m

    r_min = np.hypot(x, y)
    active = np.ones(len(x), dtype=bool)

    for step in range(max_steps):

        indices = np.where(active)[0]

        if len(indices) == 0:
            break

        x_new = x[indices] + vx[indices] * dt + 0.5 * ax[indices] * dt**2
        y_new = y[indices] + vy[indices] * dt + 0.5 * ay[indices] * dt**2

        Fx_new, Fy_new = force(x_new, y_new, kappa, R)
        ax_new = Fx_new / m
        ay_new = Fy_new / m

        vx_new = vx[indices] + 0.5 * (ax[indices] + ax_new) * dt
        vy_new = vy[indices] + 0.5 * (ay[indices] + ay_new) * dt

        x[indices] = x_new
        y[indices] = y_new
        vx[indices] = vx_new
        vy[indices] = vy_new
        ax[indices] = ax_new
        ay[indices] = ay_new

        r = np.hypot(x_new, y_new)
        r_min[indices] = np.minimum(r_min[indices], r)

        reached_detector = r >= r_det
        active[indices[reached_detector]] = False

    if np.any(active):
        raise RuntimeError('Detector radius was not reached for all particles.')

    theta_det_deg = np.degrees(np.arctan2(x, y))

    return {
        'x0': x0_values,
        'final_x': x,
        'final_y': y,
        'final_vx': vx,
        'final_vy': vy,
        'r_min': r_min,
        'theta_det_deg': theta_det_deg
    }