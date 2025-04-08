import pylbm
from pylbm.elements import Ellipse
from pylbm.boundary import BouzidiBounceBack, Neumann

# Define the domain and geometry
d = {
    'box': {'x': [0, 1], 'y': [0, 1], 'label': 0},
    'elements': [
        pylbm.STLElement('./icosaedre.stl', label=0),
        Ellipse((0.5, 0.5), 0.1, 0.1, label=1)
    ],
    'space_step': 0.01,
}

# Define the scheme
schemes = [
    {
        'velocities': list(range(9)),
        'conserved_moments': pylbm.Moments('D2Q9'),
        'polynomials': pylbm.Polynomials('D2Q9'),
        'relaxation_parameters': [0., 2. / 3.],
        'equilibrium': [
            'rho',
            'q_x',
            'q_y',
            '3/2*q_x**2/rho - 1/2*(q_x**2 + q_y**2)/rho',
            '3/2*q_y**2/rho - 1/2*(q_x**2 + q_y**2)/rho',
            'q_x*q_y/rho',
            'q_x*(q_x**2 - 3/2*(q_x**2 + q_y**2))/rho',
            'q_y*(q_y**2 - 3/2*(q_x**2 + q_y**2))/rho',
            '(q_x**2 + q_y**2)*(q_x**2 + q_y**2)/rho**2 - 5/2*(q_x**2 + q_y**2)/rho',
        ],
    },
]

# Define the initial conditions
init = {
    'method': {
        0: (BouzidiBounceBack,),
        1: (Neumann, {'value': 0}),
    },
    'init': {
        'rho': 1.,
        'q_x': 0.,
        'q_y': 0.,
    },
}

# Create the simulation
simu = pylbm.Simulation(d, schemes, init)

# Run the simulation
for i in range(100):
    simu.one_time_step()

# Visualize the results
simu.visualize()