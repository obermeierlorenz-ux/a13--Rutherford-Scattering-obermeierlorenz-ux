import numpy as np
from model import force 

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

        if r>= r_det:
            break

        else:
            raise RuntimeError('Detecto radius was not reached')

    return {'positions':np.array(positions),
            'velocities': np.array(velocities),
            'r_min': r_min,
            'steps': step +1}