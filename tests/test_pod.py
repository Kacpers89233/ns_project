import numpy as np
from pod import run_svd, detailed_analysis

def test_detailed_analysis_shape():

    rng = np.random.default_rng(0)
    u = rng.uniform(-0.1, 0.1, size=(5, 3, 4, 2)) #frames dim0 dim1 2

    U, S, VT, mean_flow = run_svd(u)

    for modes in [[0], [2], [0, 1, 2]]:
        result = detailed_analysis(U, S, VT, u.shape, modes)

        assert result.shape == u.shape
