from model import *
from globals import *

import keyboard

actor = ActorCritic()
load(actor)

env = Environment(True)
state = env.reset()

while 1:
    action = torch.argmax(actor(state)[0])
    state, reward, done = env.step(action)

    if done:
        state = env.reset()
