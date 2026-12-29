from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from storage import load_frames, save_frames

ANALYSIS_DIR = Path(__file__).resolve().parent.parent / "analysis"
SVD_DIR = ANALYSIS_DIR / "svd"

def singular_analysis(S):

    S_squared = S ** 2

    singular_squared = []

    for i in range(len(S)):
        singular_squared.append(np.sum(S_squared[:i+1])/np.sum(S_squared))

    r_values = np.arange(1, len(S) + 1) #r = number of modes kept, so it starts from 1

    SVD_DIR.mkdir(parents=True, exist_ok=True)

    #Saving the table (cumulative energy in % for the first modes)

    r_table = 10 #How many first modes to put in the table

    table = np.column_stack((r_values, 100 * np.array(singular_squared)))[:r_table]
    np.savetxt(SVD_DIR / "cumulative_energy.csv", table, delimiter=",",
               fmt=["%d", "%.3f"], header="r,cumulative_energy_percent", comments="")

    #Drawing the plot

    r_max = 20 #How many first modes to show (further on the curve is flat)
    r_marked = [1, 2, 6] #Modes marked in red

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r_values[:r_max], singular_squared[:r_max], "-o", color="black",
            linewidth=1.5, markersize=7, markerfacecolor="white")

    for r in r_marked:
        ax.plot(r, singular_squared[r-1], "o", color="firebrick", markersize=9)
        ax.annotate(f"r = {r}", (r, singular_squared[r-1]), xytext=(8, -18),
                    textcoords="offset points", color="firebrick", fontsize=12)

    ax.set_title("Cumulative energy of SVD", fontsize=14)
    ax.set_xlabel("r", fontsize=12)
    ax.set_ylabel("Cumulative sum", fontsize=12)
    ax.set_xlim(0, r_max + 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(0, r_max + 1, 2))
    ax.grid(True, linestyle=":", color="lightgray")
    ax.set_axisbelow(True)

    fig.savefig(SVD_DIR / "cumulative_error_svd.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def run_svd(u):

    mean_flow = np.mean(u, axis=0)

    u -= mean_flow

    X = u.reshape(u.shape[0], -1).T

    U, S, VT = np.linalg.svd(X, full_matrices=False)

    return U,S,VT,mean_flow

def detailed_analysis(U,S,VT,shape,modes):

    S_new = S[modes]
    U_new = U[:,modes]
    VT_new = VT[modes,:]

    u_r = (U_new * S_new) @ VT_new
    u_r = u_r.reshape(shape[1], shape[2], shape[3], shape[0])
    u_r = np.transpose(u_r, (3, 0, 1, 2))  # + mean_flow

    return u_r

def main():

    u = load_frames()
    U,S,VT,mean_flow = run_svd(u)
    singular_analysis(S)
    u_svd = detailed_analysis(U,S,VT,u.shape,[2])
    save_frames(u_svd,"frames_only3.npz")




if __name__ == "__main__" :
    main()