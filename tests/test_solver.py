import numpy as np
from solver import calculate_fieq

#The same constants as in run_simulation
C = np.array([
    [0, 1, 1, 0, -1, -1, -1, 0, 1],  # x
    [0, 0, 1, 1,  1,  0, -1, -1, -1],  # y
])
WEIGHTS = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36])

def make_flow():
    #Small flow, different in every cell; the fixed seed gives the same numbers every time
    rng = np.random.default_rng(0)
    p = rng.uniform(0.9, 1.1, size=(3, 4))
    u = rng.uniform(-0.1, 0.1, size=(3, 4, 2))
    return p, u

def test_fieq_conserves_mass():

    p, u = make_flow()

    fieq = calculate_fieq(C, p, u, WEIGHTS)
    result = np.sum(fieq, axis=2)

    np.testing.assert_allclose(result, p)

def test_fieq_conserves_momentum():

    p, u = make_flow()

    fieq = calculate_fieq(C, p, u, WEIGHTS)
    result = fieq @ C.T
    expected = p[..., None] * u

    np.testing.assert_allclose(result, expected, atol=1e-12)
