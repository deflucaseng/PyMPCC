# config/turbo_params.py
import torch

PARAM_NAMES = ['log_q_c', 'log_q_l', 'log_rho', 'log_q_ct', 'log_q_lt']
DIM = len(PARAM_NAMES)
LB = torch.tensor([-1.0, -1.0,  0.0, -1.0, -1.0], dtype=torch.double)
UB = torch.tensor([ 4.0,  4.0,  4.0,  4.0,  4.0], dtype=torch.double)

N_INIT = 10
N_ITERATIONS = 100
SIM_TIME = 10.0     # seconds per evaluation episode
N_PATHS = 3         # number of paths to average J over