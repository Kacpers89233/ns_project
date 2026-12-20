from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

import params as P
from solver import cylinder_mask
from storage import load_frames

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def vorticity(u):
    #Arg [time, dim0, dim1, 2]
    #returns [time, dim0, dim1]
    #time may be there or not - it works also for one "shot" of the simulation
    ux = u[..., 0]          # (..., dim0, dim1)
    uy = u[..., 1]

    duy_dx = np.gradient(uy, axis=-1)    # oś dim1 = x, rośnie w prawo
    dux_dy = -np.gradient(ux, axis=-2)   # oś dim0 = y, ale rośnie w dół, stąd minus

    return duy_dx - dux_dy

def main():
    u = load_frames()

    v_matrix = vorticity(u) # frames dim0 dim1

    #Hiding the cylinder (masked cells are drawn white)

    mask = np.broadcast_to(cylinder_mask(), v_matrix.shape)
    v_matrix = np.ma.masked_array(v_matrix, mask=mask)

    #Symmetric color range, so 0 is white; 99th percentile cuts the peaks at the cylinder edge

    vmax = np.percentile(np.abs(v_matrix.compressed()), 99)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(10, 3))
    img = ax.imshow(v_matrix[0], cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])

    def update(k):
        img.set_data(v_matrix[k])
        ax.set_title(f"Wirowość, krok {P.save_begin + k * P.steps}")
        return img,

    anim = FuncAnimation(fig, update, frames=len(v_matrix), interval=40)

    RESULTS_DIR.mkdir(exist_ok=True)
    anim.save(RESULTS_DIR / "vorticity.gif", writer="pillow", fps=25)

    plt.show()

    # i, j = np.indices((100, 400))
    # x, y = j, -i
    # grid = np.stack((-y, x), axis=2)
    # v_matrix = vorticity(grid)
    #
    # print(v_matrix)






if __name__ == "__main__":
    main()