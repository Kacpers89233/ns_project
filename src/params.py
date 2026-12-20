#Simulation parameters

Re = 100 #Reynold number
U = 0.1 #The speed with which the whole fluid is going
u_init = [U,0]
D = 20 #The diameter of the cylinder
dims = [5 * D,20 * D] #Dimensions of our simulation
cylinder_loc = [2.5 * D, 5.5 * D] #Location of our cylinder
tau = 3 * (U * D)/Re + 0.5

#Saving simulation results

steps = 50 #How often should the simulation data be saved
save_begin = 15000 #From which iteration start saving
end = 30000 #At which iteration stop saving
