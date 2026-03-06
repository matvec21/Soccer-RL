import torch
import torch.nn as nn
from torch.distributions import Categorical

from time import sleep

 # PEL = PLAY_EPOCH_LENGTH
settings = { 'gamma': 0.99, 'lambda': 0.95, 'clip': 0.2, 'lr': 1e-4, 'grad_norm': 1.0, 'entropy': 1e-3,
    'PEL': 1024, 'rollout': 4096, 'debug_freq': 1, 'train_epochs': 1, 'critic_lr': 1e-3, 'batch_size': 256,
    'critic_clip': 1e3, 'self_play_frac': 0.5, 'change_freq': 5 }

def load(model, name = 'Model', device = 'cpu'):
    model.load_state_dict(torch.load(name, map_location = device), strict = False)
def save(model, name = 'Model'):
    torch.save(model.state_dict(), name)
