import torch
from fenics import *
from dolfin import * 
from mshr import *
import numpy as np
import utils


class PyPOD_GP:
    def __init__(self, args, device, subdomain_config=None, loaded_mode_data=None):
        self.num_modes = args.num_modes #number of modes
        self.data_size = np.prod((args.x_dim - 1) * (args.y_dim - 1) * (args.z_dim - 1)) * 6 #number of temperature points at each time step
        self.mesh = BoxMesh(Point(0, 0, 0), Point(args.x, args.y, args.z), args.x_dim - 1, args.y_dim - 1, args.z_dim - 1) #define mesh
        self.tol = 1e-14 #for numerical stability
        self.time_steps = args.time_steps #number of time steps
        self.device = device 
        self.Nu = args.Nu #number of functional unit
        self.surfaces = args.surfaces #subdomain surface number to be used in G matrix
        self.subdomain_config = subdomain_config #configurations for subdomain
        self.degree = args.degree #degree of quadrature interation
        self.sampling_interval = args.sampling_interval
        self.task = args.task
        self.save_dir= args.save_dir
        if loaded_mode_data is None:
            self.modes_data = []
        else:
            self.modes_data = loaded_mode_data
    def prcoess_data(self, datapath):
        assert(self.time_steps > 0)
        #form mesh
        V = FunctionSpace(self.mesh, 'P', 1)
        #process subdomain
        if self.subdomain_config:
            subdomains = []
            for boundary in self.subdomain_config['boundaries']:
                subdomains.append(boundary)
            boundary_markers = MeshFunction(self.subdomain_config['dtype'], self.mesh, self.subdomain_config['degree'])
            boundary_markers.set_all(9999)
            subdomain_id = 0
            for subdomain in subdomains:
                subdomain.mark(boundary_markers, subdomain_id)
                subdomain_id += 1
        dummy = Constant(0)
        bc = DirichletBC(V, dummy, boundary_markers, self.surfaces)
        #get the cell sequence for subdomain
        ds_dofs = list(bc.get_boundary_values().keys())

        u = Function(V)
        u0 = Constant(0)
        dof_coordinates = V.tabulate_dof_coordinates()
        dofmap = V.dofmap()
        cell_to_vertex = [] #identifies which vertex belongs to which cell
        coord = [] #coordinates of each vertex of each cell
        jacobian = [] #(determinant of the) jacobian of each cell
        ds_coord = [] #coordinate of each cell in subdomain data
        for i in range(self.data_size):
            #for each cell, find the relevant data
            dofs = dofmap.cell_dofs(i)
            cell_to_vertex.extend(dofs)
            cell = Cell(self.mesh, i)
            coord.append(dof_coordinates[dofs])
            jacobian.append(cell.volume())
        for i in range(len(ds_dofs)):
            #for each cell in subdomain, find the relevant data
            ds_coord.append(dof_coordinates[ds_dofs[i]])

        jacobian = torch.tensor(jacobian, dtype=torch.float64).to(self.device)
        coord = torch.from_numpy(np.array(coord)).to(self.device)

        ds_coord = torch.from_numpy(np.array(ds_coord)).double().to(self.device)
        solution = [0] * self.time_steps #read in data
        vertex_data = [] #this is the value on each vertex
        cell_values = torch.zeros(self.time_steps, 4, self.data_size, dtype=torch.float64).to(self.device)

        for i in range(self.time_steps):
            filename = datapath[i]
            #read in the data
            solution_file = HDF5File(self.mesh.mpi_comm(), filename, "r")
            solution_file.read(u, "solution")
            solution[i] = interpolate(u0,V)
            solution[i].assign(u)
            s = solution[i].vector()[:]
            vertex_data.append(s)
            data = torch.from_numpy(np.array([s[x] for x in cell_to_vertex])).to(self.device).to(cell_values.dtype)
            cell_values[i] = data.reshape(-1, 4).t() #each row is vertex i of tetrahedron
        vertex_data = torch.from_numpy(np.array(vertex_data)).to(self.device)
        return cell_values, vertex_data, cell_to_vertex, coord, jacobian, ds_dofs, ds_coord,dof_coordinates
    
    def read_modes(self, datapath, idx=-1):
        V = FunctionSpace(self.mesh, 'P', 1)
        dofmap = V.dofmap()
        cell_to_vertex = []
        for i in range(self.data_size):
            dofs = dofmap.cell_dofs(i)
            cell_to_vertex.extend(dofs)

        if isinstance(self.num_modes, list):
            assert(idx>=0)
            num_modes = self.num_modes[idx]
        else:
            num_modes = self.num_modes
        modes = torch.zeros(num_modes, 4, self.data_size).double().to(self.device)
        modes_data = []
        for i in range(self.time_steps):
            filename = datapath[i]
            solution_file = HDF5File(self.mesh.mpi_comm(), filename, "r")
            solution_file.read(u, "solution")
            sol = interpolate(u0,V)
            sol.assign(u)
            s = sol.vector()[:]
            modes_data.append(s)

        for i in range(num_modes):
            m = torch.tensor([modes_data[i][x] for x in cell_to_vertex], dtype=torch.float64).to(self.device).reshape(-1, 4).t()
            modes[i] = m
        
        self.modes_data.append(modes_data.cpu())
        return modes

    def train(self, density_expression, heat_expression, pd_func, kappa_expression,datapath = [], h_c=1.0, idx=-1):
        if self.task ==  "calculate_A":
            #process the input
            data, vertex_data, cell_to_vertex, coord, jacobian, ds_dofs, ds_coord,dof_coordinates = self.prcoess_data(datapath)

            #manipulate coordinates for efficient computation 
            grad_coord = coord.permute(1, 0, 2).reshape(-1, 4, 3).reshape(4, -1, 3)
            temp_coord = coord.permute(2, 1, 0).reshape(3, 4, -1)
            w = utils.get_quad_points(4, self.device)
            interp_coord = utils.get_interp_coord(temp_coord, w)
            coord = coord.permute(2, 0, 1).reshape(4, -1, 3).reshape(3, -1)

            #save
            torch.save({
                'data': data,
                'vertex_data': vertex_data,
                'cell_to_vertex': cell_to_vertex,
                'coord': coord,
                'jacobian': jacobian,
                'ds_dofs': ds_dofs,
                'ds_coord': ds_coord,
                'grad_coord': grad_coord,
                'temp_coord' : temp_coord,
                'w' : w,
                'interp_coord' : interp_coord
            }, f'{self.save_dir}processed_data.pt')

            np.save( f'{self.save_dir}dof_coords.npy',dof_coordinates)

            A = utils.calc_A(data, self.time_steps, jacobian.to(data.dtype), self.device, self.degree)
            torch.save(A,f'{self.save_dir}A.pt')
            return

        elif self.task == "get_eigenvalue":
            #load A matrix
            A = torch.load(f'{self.save_dir}A.pt')
            A_double = A.double()
            # run linalg
            L, Q = torch.linalg.eigh(A_double)
            L = (L).real
            L = torch.flip(L,dims=(0,))
            torch.save({
                'L' : L,
                'Q' : Q
            },f'{self.save_dir}eigenstuff.pt')
            return 
        elif self.task ==  "train_POD":
            A = torch.load(f'{self.save_dir}A.pt')
            checkpoint = torch.load(f'{self.save_dir}processed_data.pt')
            vertex_data = checkpoint['vertex_data']
            cell_to_vertex = checkpoint['cell_to_vertex']
            jacobian = checkpoint['jacobian']
            ds_dofs = checkpoint["ds_dofs"]
            num_modes = self.num_modes
            #currently recomputes eigenvals, will adjust later to save the small amount of time
            modes_data = utils.get_modes(A, vertex_data, num_modes, self.time_steps, jacobian, cell_to_vertex, self.degree, torch.float64)
            modes = torch.zeros(num_modes, 4, self.data_size).double().to(self.device)
            ds_modes = torch.zeros(num_modes, 3, len(ds_dofs) // 3).double().to(self.device)
            for i in range(num_modes):
                m = torch.tensor([modes_data[i][x] for x in cell_to_vertex], dtype=torch.float64).to(self.device).reshape(-1, 4).t()
                d = torch.tensor([modes_data[i][x] for x in ds_dofs], dtype=torch.float64).to(self.device).reshape(-1, 3).t()
                modes[i] = m
                ds_modes[i] = d
                torch.save({
                    'modes': modes,
                    'ds_modes': ds_modes,
                    'modes_data': torch.tensor(np.array(modes_data), dtype=torch.float64)  # (num_modes, num_vertices)
                }, f'{self.save_dir}POD_modes.pt')
            return
        elif self.task == "calculate_C":
            #model implements a load mode feature, could use instead of manual loading here- Thomas Hogeboon
            mode_stuff = torch.load(f'{self.save_dir}POD_modes.pt')
            modes = mode_stuff['modes']
            checkpoint = torch.load(f'{self.save_dir}processed_data.pt')
            coord = checkpoint["coord"]
            jacobian = checkpoint["jacobian"]
            num_modes = self.num_modes

            C = utils.calc_C(modes, num_modes, jacobian, density_expression, heat_expression, coord, self.device, self.degree, torch.float64)

            torch.save(C,f'{self.save_dir}C.pt')

        elif self.task == "calculate_G":
            mode_stuff = torch.load(f'{self.save_dir}POD_modes.pt')
            modes = mode_stuff['modes']
            ds_modes = mode_stuff["ds_modes"]
            num_modes = self.num_modes
            checkpoint = torch.load(f'{self.save_dir}processed_data.pt')
            coord = checkpoint["coord"]
            grad_coord = checkpoint["grad_coord"]
            jacobian = checkpoint["jacobian"]
            ds_coord = checkpoint["ds_coord"]

            #compute jacobian for surface integral
            temp_ds_coord = ds_coord.reshape(-1, 3, 3).permute(1, 0, 2).reshape(-1, 3, 3).reshape(3, -1, 3)
            t1 = temp_ds_coord[1] - temp_ds_coord[0]
            t2 = temp_ds_coord[2] - temp_ds_coord[0]
            t3 = torch.cross(t1, t2)
            ds_area = (t3 * t3).sum(dim=-1).sqrt() / 2

            G = utils.calc_G(modes, num_modes, kappa_expression, h_c, jacobian, coord, grad_coord, ds_area, ds_modes)

            torch.save(G,f'{self.save_dir}G.pt')
        elif self.task == "calculate_P":
            mode_stuff = torch.load(f'{self.save_dir}POD_modes.pt')
            modes = mode_stuff['modes']
            num_modes = self.num_modes
            checkpoint = torch.load(f'{self.save_dir}processed_data.pt')
            interp_coord = checkpoint["interp_coord"]
            jacobian = checkpoint["jacobian"]
            #calculate for all functional units, to be used when doing prediction over entire chip and not over each individual functional units
            P = torch.zeros(self.Nu, num_modes).double().to(self.device)
            for i in range(self.Nu):
                P_vec = utils.calc_P(modes, num_modes, jacobian, pd_func, interp_coord, self.degree, self.device, torch.float64, i)
                P[i] = P_vec.squeeze(dim=-1)
            P = P.t()
            return P

        else:
            #set the number of modes to use
            if isinstance(self.num_modes, list):
                assert(idx>=0)
                num_modes = self.num_modes[idx]
            else:
                num_modes = self.num_modes
            #process the input
            data, vertex_data, cell_to_vertex, coord, jacobian, ds_dofs, ds_coord = self.prcoess_data(datapath)
        
            #Compute A matrix
            A = utils.calc_A(data, self.time_steps, jacobian.to(data.dtype), self.device, self.degree)
            #Compute POD modes
            modes_data = utils.get_modes(A, vertex_data, num_modes, self.time_steps, jacobian, cell_to_vertex, self.degree, torch.float64)

            #read in modes
            modes = torch.zeros(num_modes, 4, self.data_size).double().to(self.device)
            ds_modes = torch.zeros(num_modes, 3, len(ds_dofs) // 3).double().to(self.device)
            for i in range(num_modes):
                m = torch.tensor([modes_data[i][x] for x in cell_to_vertex], dtype=torch.float64).to(self.device).reshape(-1, 4).t()
                d = torch.tensor([modes_data[i][x] for x in ds_dofs], dtype=torch.float64).to(self.device).reshape(-1, 3).t()
                modes[i] = m
                ds_modes[i] = d

            #Compute C matrix
            C = utils.calc_C(modes, num_modes, jacobian, density_expression, heat_expression, coord, self.device, self.degree, torch.float64)
            #compute jacobian for surface integral
            temp_ds_coord = ds_coord.reshape(-1, 3, 3).permute(1, 0, 2).reshape(-1, 3, 3).reshape(3, -1, 3)
            t1 = temp_ds_coord[1] - temp_ds_coord[0]
            t2 = temp_ds_coord[2] - temp_ds_coord[0]
            t3 = torch.cross(t1, t2)
            ds_area = (t3 * t3).sum(dim=-1).sqrt() / 2
            
            #Compute G matrix
            G = utils.calc_G(modes, num_modes, kappa_expression, h_c, jacobian, coord, grad_coord, ds_area, ds_modes)
            #Compute P vector
            if idx != -1:
                #calculate specifically for a single functional unit
                P = utils.calc_P(modes, num_modes, jacobian, pd_func, interp_coord, self.degree, self.device, torch.float64)
            else:
                #calculate for all functional units, to be used when doing prediction over entire chip and not over each individual functional units
                P = torch.zeros(self.Nu, num_modes).double().to(self.device)
                for i in range(self.Nu):
                    P_vec = utils.calc_P(modes, num_modes, jacobian, pd_func, interp_coord, self.degree, self.device, torch.float64, i)
                    P[i] = P_vec.squeeze(dim=-1)
                P = P.t()
            
            #save modes for temperature
            self.modes_data.append(torch.tensor(modes_data, dtype=torch.float64).to('cpu'))
            #save modes to storage for later - Thomas Hogeboon
            torch.save(self.modes_data, "modes_list_all.pt")
            return C, G, P

    def infer(self, C, G, P, multiple=True):
        #run ODE solver
        ode_solver = utils.POD_ODE_Solver(C, G, P, self.time_steps, self.num_modes, self.sampling_interval / 20, self.sampling_interval, multiple)
        CU = ode_solver.solve()
        return CU
        
    def predict_thermal(self, CU, multiple=True):
        Nu = self.Nu
        if not multiple:
            self.Nu = 1
        CU = CU.reshape(self.Nu, self.time_steps, self.num_modes)
        #move modes to proper device
        for i in range(self.Nu):
            self.modes_data[i] = self.modes_data[i].to(self.device)
        #predict thermal
        temps = []
        for j in range(self.Nu):
            temp = torch.zeros(self.time_steps, self.modes_data[j].shape[-1]).double().to(self.device)
            for i in range(self.time_steps):
                x = CU[j][i].reshape(1,-1).t()
                x = x.reshape(-1,1)
                temp[i] = (self.modes_data[j] * x).sum(dim=0)
            temps.append(temp)
        self.Nu = Nu
        return temps