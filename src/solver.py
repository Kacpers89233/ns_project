import numpy as np

def feq(sim_matrix,){
    #Idea jest tu taka, żeby policzyć to dla całej macierzy naraz
    #Jeszcze wypadałoby dorobić macierze u oraz p dla całej macierzy.

}

def main():

    Re = 100 #Reynold number
    U = 0.1 #The speed with which the whole fluid is going
    u_init = [U,0]
    D = 20 #The diameter of the cylinder
    dims = [5 * D,20 * D] #Dimensions of our simulation
    cylinder_loc = [2.5 * D, 5.5 * D] #Location of our cylinder

    p = 1 #Initial quantity at each cell
    c = np.array([
        [0, 1, 0, -1, 0, 1, -1, -1, 1],  # składowa x
        [0, 0, 1, 0, -1, 1, 1, -1, -1],  # składowa y
    ]) # c0, c1, c2, ..., c9 - constants
    weights = [4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36]

    sim_matrix = np.zeros((dims[0], dims[1], 9))
    Y, X = np.indices((dims[0], dims[1]))
    mask = (X - cylinder_loc[1])**2 + (Y - cylinder_loc[0]-1)**2 <= D**2 /4







    print(sim_matrix.shape)




if __name__ == "__main__":
    main()
