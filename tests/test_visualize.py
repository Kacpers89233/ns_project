import numpy as np
from visualize import vorticity
def test_vorticity_uniform_flow():

    data = np.ones((3,4,2))
    data[..., 1] = 0

    result = vorticity(data)
    expected = np.zeros((3,4))

    np.testing.assert_allclose(result,expected)

def test_vorticity_shear_flow():

    data = np.ones((3,4,2))
    x,y,z = np.indices((3,4,2))
    data = data * x[...]
    data[..., 1 ] = 0

    result = vorticity(data)
    expected = np.ones((3,4))

    np.testing.assert_allclose(result,expected)
