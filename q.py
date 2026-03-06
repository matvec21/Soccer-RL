import torch
import torch.multiprocessing as mp

from model import ActorCritic
from play import play
from train import train
from globals import load, settings

import os

PLAY_PROCS = 4

if __name__ == '__main__':
    if not os.path.exists('Temp'):
        os.makedirs('Temp')
    mp.set_start_method('spawn', force = True)

    modelcpu = ActorCritic()
    modelcpu.share_memory()

    manager = mp.Manager()
    queue = manager.Queue()

    procs = []
    for i in range(PLAY_PROCS):
        p = mp.Process(target = play, args = (modelcpu, queue), daemon = True)
        p.start()
        procs.append(p)

    train(modelcpu, queue)
