import numpy as np
import matplotlib.pyplot as plt
from model import potential_energy

def main():
    kappa = 1.0
    R = 1.0

    x = np.linspace(-4, 4, 400)
    y = np.linspace(-4, 4, 400)

    X, Y = np.meshgrid(x, y)

    U = potential_energy(X , Y, kappa, R)

    U_inside_at_R = kappa / (2*R) * (3-R**2 / R**2)
    U_outside_at_R = kappa / R

    print('Interior value at r = R:', U_inside_at_R)
    print('Extorior value at r = R:', U_outside_at_R)


    fig, ax = plt.subplots()
    image= ax.pcolormesh(X, Y, U, shading='auto', cmap='viridis')
    circle = plt.Circle((0, 0),
                        R,
                        fill=False,
                        color='red',
                        linewidth=2,
                        label=r'$r = R$')
    ax.add_patch(circle)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Potential Energy of a Uniformly Charged Sphere')
    ax.set_aspect('equal')
    ax.legend()
    fig.colorbar(image, ax=ax, label='Potential energy')

    plt.tight_layout()
    plt.savefig('potential_heatmap.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    main()