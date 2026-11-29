import numpy as np

def potential_energy(x, y, kappa=1.0, R=1.0):

    if R<=0:
        raise ValueError('R must be postive')

    # x and y in arrays for later applications
    x = np.asarray(x, dtype = float)
    y = np.asarray(y, dtype = float)
    r = np.hypot(x, y)

    inside = kappa / (2*R) * (3-r**2 / R**2)

    #verhintert einen error bei devition durch 0
    with np.errstate(divide = 'ignore'):
        outside = kappa / r

    #np.where prüft ob der punkt innerhalb oder ausserhalb liegt
    # mit r<R und gibt dann nur diesen wert zurück
    return np.where(r<R, inside, outside)