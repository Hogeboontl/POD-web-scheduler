import argparse

#builds parser item from config below
#currently does not restrict the user input based on the metadata dictionary in config args.
def add_flags_from_config(parser, config_dict):

    def OrNone(default):
        def func(x):
            if x.lower() == "none":
                return None
            elif default is None:
                return str(x)
            else:
                return type(default)(x)

        return func

    for param in config_dict:
        entry = config_dict[param]
        
        if len(entry) == 2:
            default, description = entry
            meta = {}
        elif len(entry) == 3:
            default, description,meta = entry
        else:
            raise ValueError(f"Invalid config entry for {param}")
        try:
            if isinstance(default, dict):
                parser = add_flags_from_config(parser, default)
            elif isinstance(default, list):
                if len(default) > 0:
                    parser.add_argument(
                            f"--{param}",
                            action="append",
                            type=type(default[0]),
                            default=default,
                            help=description
                    )
                else:
                    parser.add_argument(f"--{param}", action="append", default=default, help=description)
            else:
                parser.add_argument(f"--{param}", type=OrNone(default), default=default, help=description)
        except argparse.ArgumentError:
            print(
                f"Could not add flag for param {param} because it was already present."
            )
    return parser
config_args = {
    'training_config': {
        'x': (0.014, 'space dimension for x-axis in mesh, the length of the chip'),
        'y': (0.012, 'space dimension for y-axis in mesh, the width of the chip'),
        'z': (0.00065, 'space dimension for z-axis in mesh, the thickness of the chip'),
        'x-dim': (129, 'number of cells in x-axis'),
        'y-dim': (129, 'number of cells in y-axis'),
        'z-dim': (14, 'number of cells in z-axis'),
        'time-steps': (240, 'time steps for discretization'),
        'cuda': (-1, 'which cuda device to use (-1 for cpu training)'),
        'tol': (1e-14, 'padding for float point comparisons'),
        'num-modes': (8, 'the number of modes to use, could be integer or list'),
        'Nu': (11, 'the number of functional units'),
        'surfaces': (5, 'subdomain of interests for G matrix'),
        'sampling-interval':(4.347826086956521e-6, 'the last time step'),
        'degree': (2, 'the degree of polynomials to integrate'),
        'steps': (20, 'the number of steps to take to solve the ODE'),
        'save': (0, 'whether or not to save training results'),
        'save-dir':('log', 'paths to the direcotry to save training results'),
        'task': ('both', '''which task to perform, can be one of the following: 
        train, predict, both, calculate_A,get_eigenvalue, calculate_C, calculate_G, calculate_P, train_POD, solve_ODE, post_process_all,
        '''),
        'save-format': ('txt', 'which format to save/read the trained constants, can be any of [txt, csv]', {"type": "select", "options": ["txt","csv"]}),
        'thickactl' : (1.35e-4, 'vertical thickness of the active (powered) layer'),
        'thick_Sio2' : (0.0000557976, 'thickness of the siO2 layer'),
        'D_0' : (2.33e3, 'Density of device layer and substrate'),
        'D_1' : (2.65e3, 'Density of Sio2'),
        'K_0' : (100.0, 'Thermal conductivity of device layer and substrate'),
        'K_1' : (1.2, 'thermal conductivity of Sio2'),
        'C_0' : (751.1, 'Specific heat of device layer and substrate'),
        'C_1' : (680.0, 'specific heat of Sio2'),
        'h_c' : (2.40598e4, 'The heat transfer coefficient for convective BCs'),
        'fem_file' : ("temp", 'name of the fem files inside the zip'),
        'power_trace_file' : ("temp", 'name of the power trace file'),
        'floorplan_file' : ("temp", 'name of the floorplan file')
    }
}

parser = argparse.ArgumentParser()
for _, config_dict in config_args.items():
    parser = add_flags_from_config(parser, config_dict)