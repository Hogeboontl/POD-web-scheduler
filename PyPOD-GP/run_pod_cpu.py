import torch
from fenics import *
from dolfin import * 
from mshr import *
import numpy as np
import time
import h5py
import utils
from config import parser
from pypod_gp import PyPOD_GP
from mpi4py import MPI
import sys
import pandas as pd
from utils import POD_ODE_Solver
import os

#this code computes the POD modes over the whole chip. Meaning this will be a lot less accurate for non smooth global power excitations
#however, it is a lot more time and space efficient.

#This is the code that will get used for the POD simulations until multi block can be added.

# The FEM training data has to have the same dimensions and cell counts as described in the config, as this code requires it (this can be 
# seen in pypod_gp.py line 75) 

#ODE solver substep appears to also be hardcoded.

#predict on the other code isn't correct

# Thomas Hogeboon

def run_prediction(args):

    def density_expression(coord):
        coord = coord[2].reshape(-1, 4).t().sum(dim=0)/4
        return torch.where(coord <= z_active_top + args.tol, args.D_0, args.D_1) 

    def heat_expression(coord):
        coord = coord[2].reshape(-1, 4).t().sum(dim=0)/4
        return torch.where(coord <= z_active_top + args.tol, args.C_0, args.C_1)
    
    def kappa_expression(coord):
        coord = coord[2].reshape(-1, 4).t().sum(dim=0)/4
        return torch.where(coord <= z_active_top + args.tol, args.K_0, args.K_1)

    def pd_func(x, Nu2):
        x2 = x[2]
        x1 = x[1]
        x0 = x[0]
        ret = torch.zeros_like(x0)
        condition = (x2 > z_active_top - thick_actl) & (x2< z_active_top) & (x0 >= flp[Nu2][2]) & (x0 < (flp[Nu2][0] + flp[Nu2][2] +tol)) & (x1 >= flp[Nu2][3]) & (x1 < (flp[Nu2][3] +flp[Nu2][1] + tol))
        ret[condition]+=1.0
        return ret

    class BoundaryX0(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[0], args.x, args.tol)

    class BoundaryX1(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[0], 0, args.tol)

    class BoundaryY0(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[1], 0, args.tol)

    class BoundaryY1(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[1], args.y, args.tol)
    class BoundaryZ0(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[2], args.z, args.tol)

    class BoundaryZ1(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[2], 0, args.tol)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    subdomain_data ={
        'dtype': 'size_t',
        'degree': 2,
        'boundaries': [BoundaryX0(), BoundaryX1(), BoundaryY0(), BoundaryY1(), BoundaryZ0(), BoundaryZ1()]
    }

    flp = np.loadtxt(args.floorplan_file) # floorplan, this gets adjusted by user- Thomas Hogeboon
    thick_actl = args.thickactl #load some variables from config, will need to be cleaned up later- Thomas Hogeboon
    z_top = args.z
    z_active_top = z_top - args.thick_Sio2

    device = 'cuda:' + str(args.cuda) if int(args.cuda) >= 0 else 'cpu'

    tol = args.tol
    h_c = args.h_c

    if args.task == "calculate_A":
        print(device)
        datapath = []
        for i in range(args.time_steps):
            datapath.append(args.fem_file + f'{i}h5') # FEM time step, this gets adjusted by user- Thomas Hogeboon

        model = PyPOD_GP(args, device, subdomain_data)
        model.train(density_expression, heat_expression, pd_func, kappa_expression, datapath, h_c)


    elif args.task == "get_eigenvalue":
        print(device)
        datapath = []
        for i in range(args.time_steps):
            datapath.append(args.fem_file + f'{i}h5') # FEM time step, this gets adjusted by user- Thomas Hogeboon

        model = PyPOD_GP(args, device, subdomain_data)
        model.train(density_expression, heat_expression, pd_func, kappa_expression, datapath, h_c)

    elif args.task ==  "train_POD":
        print(device)
        model = PyPOD_GP(args, device, subdomain_data)
        model.train(density_expression, heat_expression, pd_func, kappa_expression, h_c)

    elif args.task == "calculate_C":
        print(device)
        model = PyPOD_GP(args, device, subdomain_data)
        model.train(density_expression, heat_expression, pd_func, kappa_expression, h_c)

    elif args.task == "calculate_G":
        print(device)
        model = PyPOD_GP(args, device, subdomain_data)
        model.train(density_expression, heat_expression, pd_func, kappa_expression, h_c)

    elif args.task == "calculate_P": 
        print(device)
        model = PyPOD_GP(args, device, subdomain_data)
        P = model.train(density_expression, heat_expression, pd_func, kappa_expression, h_c)
        pds = np.loadtxt(args.power_trace_file) 
        for i in range(args.time_steps):
            for j in range(args.Nu):
                pds[i,j] = pds[i,j] / (flp[j,0] * flp[j,1] * thick_actl)
        pds = torch.tensor(pds, dtype=torch.float64).to(device)

        Ps_matrix = torch.zeros(args.time_steps, args.num_modes).double().to(device)
        for i in range(args.time_steps):
            for j in range(args.num_modes):
                Ps_matrix[i][j] = (P[j] * pds[i]).sum()

        Ps_matrix = Ps_matrix.t()
        torch.save(Ps_matrix,f'{args.save_dir}P_mat_w_ptrace.pt')

    elif args.task == "solve_ODE":
        model = PyPOD_GP(args, device, subdomain_data)
        C = torch.load(f'{args.save_dir}C.pt')
        G = torch.load(f'{args.save_dir}G.pt')
        Ps_matrix = torch.load(f'{args.save_dir}P_mat_w_ptrace.pt')
        CU = model.infer(C, G, Ps_matrix, multiple=False)
        torch.save(CU,f'{args.save_dir}CU.pt')

    elif args.task == "post_process_all":
        mode_stuff = torch.load(f'{args.save_dir}POD_modes.pt')
        modes_data = mode_stuff['modes_data']
        model = PyPOD_GP(args, device, subdomain_data, loaded_mode_data=modes_data)
        CU = torch.load(f'{args.save_dir}CU.pt')
        temps = model.predict_thermal(CU, multiple=False)
        temps = temps[0] #minor adjustment since temps should just be a list of 1. - by Thomas Hogeboon
        if args.save_format == 'csv':
            df = pd.DataFrame(temps.detach().cpu().numpy()) #convert to a dataframe
            df.to_csv(args.save_dir + "temps.csv",index=False, header=False) #save to file
        elif args.save_format == 'txt':
            np.savetxt(args.save_dir + "temps.txt", temps.detach().cpu().numpy())





    elif args.task ==  'train':
        print(device)

        model = PyPOD_GP(args, device, subdomain_data)

        datapath = []
        for i in range(args.time_steps):
            datapath.append(args.fem_file + f'{i}h5') # FEM time step, this gets adjusted by user- Thomas Hogeboon

        C, G, P = model.train(datapath, density_expression, heat_expression, pd_func, kappa_expression, h_c)
        if args.save_format == 'csv':
            Cs = pd.DataFrame(C.detach().cpu().numpy())
            Cs.to_csv(args.save_dir + "C" + ".csv", index=False, header=False)
            Gs = pd.DataFrame(G.detach().cpu().numpy())
            Gs.to_csv(args.save_dir + "G" + ".csv", index=False, header=False)
            Ps = pd.DataFrame(P.detach().cpu().numpy())
            Ps.to_csv(args.save_dir + "P" +".csv", index=False, header=False)
        elif args.save_format == 'txt':
            np.savetxt(args.save_dir + "C" + ".txt", C.detach().cpu().numpy())
            np.savetxt(args.save_dir + "G" + ".txt", G.detach().cpu().numpy())
            np.savetxt(args.save_dir + "P"  + ".txt", P.detach().cpu().numpy())
        else:
            raise NotImplementedError("save format not supported")
    
    
    elif args.task ==  'both':
        print(device)

        model = PyPOD_GP(args, device, subdomain_data)

        datapath = []
        for i in range(args.time_steps):
            datapath.append(args.fem_file + f'{i}h5') # FEM time step, this gets adjusted by user- Thomas Hogeboon

        C, G, P = model.train(datapath, density_expression, heat_expression, pd_func, kappa_expression, h_c)
        if args.save_format == 'csv':
            Cs = pd.DataFrame(C.detach().cpu().numpy())
            Cs.to_csv(args.save_dir + "C" + ".csv", index=False, header=False)
            Gs = pd.DataFrame(G.detach().cpu().numpy())
            Gs.to_csv(args.save_dir + "G" + ".csv", index=False, header=False)
            Ps = pd.DataFrame(P.detach().cpu().numpy())
            Ps.to_csv(args.save_dir + "P" +".csv", index=False, header=False)
        elif args.save_format == 'txt':
            np.savetxt(args.save_dir + "C" + ".txt", C.detach().cpu().numpy())
            np.savetxt(args.save_dir + "G" + ".txt", G.detach().cpu().numpy())
            np.savetxt(args.save_dir + "P"  + ".txt", P.detach().cpu().numpy())
        else:
            raise NotImplementedError("save format not supported")

        #compute p matrix and power density
        pds = np.loadtxt(args.power_trace_file) # starts as a power trace, input power trace files. this gets adjusted by user- Thomas Hogeboon
        for i in range(args.time_steps):
            for j in range(args.Nu):
                pds[i,j] = pds[i,j] / (flp[j,0] * flp[j,1] * thick_actl)
        pds = torch.tensor(pds, dtype=torch.float64).to(device)

        Ps_matrix = torch.zeros(args.time_steps, args.num_modes).double().to(device)
        for i in range(args.time_steps):
            for j in range(args.num_modes):
                Ps_matrix[i][j] = (P[j] * pds[i]).sum()

        Ps_matrix = Ps_matrix.t()

        CU = model.infer(C, G, Ps_matrix, multiple=False)
        temps = model.predict_thermal(CU, multiple=False)
        temps = temps[0] #minor adjustment since temps should just be a list of 1. - by Thomas Hogeboon
        if args.save_format == 'csv':
            df = pd.DataFrame(temps.detach().cpu().numpy()) #convert to a dataframe
            df.to_csv(args.save_dir + "temps.csv",index=False, header=False) #save to file
        elif args.save_format == 'txt':
            np.savetxt(args.save_dir + "temps.txt", temps.detach().cpu().numpy())

    elif args.task == "predict": #currently no saving of POD modes, will have to change - Thomas Hogeboon

        #load POD modes
        filename = "modes_list_all.pt"
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"Cannot load modes: file '{filename}' does not exist.")

        loaded_modes = torch.load(filename)

        #create model 
        model = PyPOD_GP(args, device, subdomain_data,loaded_modes)

        #load previous matrices
        if args.save_format == 'txt':
            C = np.loadtxt(args.save_dir + "C" + ".txt")
            G = np.loadtxt(args.save_dir + "G" +  ".txt")
            P = np.loadtxt(args.save_dir + "P" +".txt")
        elif args.save_format == 'csv':
            C = np.genfromtxt(args.save_dir + "C" +  ".csv", delimiter=",")
            G = np.genfromtxt(args.save_dir + "G" + ".csv", delimiter=",")
            P = np.genfromtxt(args.save_dir + "P" +  ".csv", delimiter=",")


        #make them all tensors again
        P = torch.tensor(P, dtype=torch.float64).to(device)
        C = torch.tensor(C, dtype=torch.float64).to(device)
        G = torch.tensor(G, dtype=torch.float64).to(device)

        #compute p matrix and power density
        pds = np.loadtxt(args.power_trace_file) # starts as a power trace, input power trace files. this gets adjusted by user- Thomas Hogeboon
        for i in range(args.time_steps):
            for j in range(args.Nu):
                pds[i,j] = pds[i,j] / (flp[j,0] * flp[j,1] * thick_actl)
        pds = torch.tensor(pds, dtype=torch.float64).to(device)

        Ps_matrix = torch.zeros(args.time_steps, args.num_modes).double().to(device)
        for i in range(args.time_steps):
            for j in range(args.num_modes):
                Ps_matrix[i][j] = (P[j] * pds[i]).sum()

        Ps_matrix = Ps_matrix.t()

        #predict and save 
        CU = model.infer(C, G, Ps_matrix, multiple=False)
        temps = model.predict_thermal(CU, multiple=False)
        temps = temps[0] #minor adjustment since temps should just be a list of 1. - by Thomas Hogeboon
        if args.save_format == 'csv':
            df = pd.DataFrame(temps.detach().cpu().numpy()) #convert to a dataframe
            df.to_csv(args.save_dir + "temps.csv",index=False, header=False) #save to file
        elif args.save_format == 'txt':
            np.savetxt(args.save_dir + "temps.txt", temps.detach().cpu().numpy())


if __name__ == '__main__':
    args = parser.parse_args()
    run_prediction(args)