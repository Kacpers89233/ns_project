import numpy as np

import params as P
from storage import save_frames

def calculate_fieq(c,p,u,weights):
    fieq1 = 3 * u @ c  # dim0 dim1 9
    fieq2 = 4.5 * (u @ c) * (u @ c)  # dim0 dim1 9
    fieq3 = 1.5 * np.sum(u * u, axis=2)[..., None]  # dim0 dim1
    fieq = (1 + fieq1 + fieq2 - fieq3) * weights * p[..., None]

    return fieq

def cylinder_mask():
    #True inside the cylinder, shape dim0 dim1
    Y, X = np.indices((P.dims[0], P.dims[1])) #dim0 dim1
    return (X - P.cylinder_loc[1])**2 + (Y - P.cylinder_loc[0]-5)**2 <= P.D**2 /4

def run_simulation():

    c = np.array([
        [0, 1, 1, 0, -1, -1, -1, 0, 1],  # składowa x
        [0, 0, 1, 1,  1,  0, -1, -1, -1],  # składowa y
    ]) # c0, c1, c2, ..., c9 - constants
    weights = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])
    opposite = [0, 5, 6, 7, 8, 1, 2, 3, 4]

    shifts = np.roll(c,shift = 1,axis = 0)
    shifts[0,:] *= -1

    #Maska

    mask = cylinder_mask() #dim0 dim1
    Y, X = np.indices((P.dims[0], P.dims[1])) #dim0 dim1

    #Inicjalizacja

    p = np.ones((P.dims[0],P.dims[1])) #dim0 dim1
    u = np.zeros((P.dims[0],P.dims[1],2),) #dim0 dim1 2
    u[...,0] = P.U # [ux,uy]
    u[..., 1] = 0.2 * P.U * np.sin(2 * np.pi * X / P.dims[1])

    fieq = calculate_fieq(c,p,u,weights) # dim0 dim1 9

    sim_matrix = fieq # dim0 dim1 9

    #Saving simulation results

    u_frames = []

    for k in range(0,P.end,1):

        #Counting p and u to later get fieq for whole matrix

        p = np.sum(sim_matrix,axis = 2) #dim0 dim1
        u = sim_matrix @ c.T #dim0 dim1 2
        u = u / p[...,None] #dim0 dim1 2

        if k%P.steps == 0 and k >= P.save_begin:
            u_frames.append(u)

        #Counting fieq for whole simulation

        fieq = calculate_fieq(c,p,u,weights)

        #Actualizing fi

        cylinder = sim_matrix[mask]

        sim_matrix = sim_matrix - (1/P.tau) * (sim_matrix - fieq)

        #Reversing arrows in the cylinder

        sim_matrix[mask] = cylinder[:,opposite]

        #Streaming the particles :

        for i, shift in enumerate(shifts.T):
            sim_matrix[:,:,i] = np.roll(sim_matrix[:,:,i],shift = shift,axis = (0,1))

        #The left bound : we don't want to stream

        u_left = np.zeros((P.dims[0],1,2))
        u_left[...,0] = P.U

        left_fieq = calculate_fieq(c,np.ones((P.dims[0],1)),u_left,weights)
        sim_matrix[:,0:1,:] = left_fieq

        sim_matrix[:, -1, :] = sim_matrix[:, -2, :]

    return u_frames

def main():

    u_frames = run_simulation()
    save_frames(u_frames)

if __name__ == "__main__":
    main()
