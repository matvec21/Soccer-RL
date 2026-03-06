from globals import *
from env import Environment

import os, random

def GAE(rewards, done, values, next_value):
    gae = 0
    for i in reversed(range(len(rewards))):
        gae = rewards[i] + settings['gamma'] * (~done[i]) * (next_value + settings['lambda'] * gae) - values[i]
        rewards[i] = gae
        next_value = values[i]

def play(model, queue):
    PEL = settings['PEL']

    torch.set_grad_enabled(False)
    env = Environment(False)

    epochs = 0
    size, state, done = -1, env.reset(), False
    while True:
        epochs += 1
        # state, action, value, logprob, reward, done
        memory = [torch.empty((PEL, Environment.input_dim)),
            torch.empty((PEL, ), dtype = torch.int32), torch.empty((PEL, )),
            torch.empty((PEL, )), torch.empty((PEL, )),
            torch.empty((PEL, ), dtype = torch.bool)]

        while size < PEL:
            if size >= 0:
                save = (state.squeeze(), action, value, logprob, reward, done)
                for i in range(len(memory)):
                    memory[i][size] = save[i]
                state = env.reset() if done else _state

            preds, value = model(state)

            dist = Categorical(preds)
            action = dist.sample()
            logprob = dist.log_prob(action)

            _state, reward, done = env.step(action)
            reward += env.get_reward()
            size += 1
        size = 0

        d = memory[5].sum().item()
        avg_length = PEL / d if d != 0 else PEL
        avg_reward = memory[4].sum().item()

        GAE(memory[4], memory[5], memory[2], value) # rewards, done, values, next_value
        memory[5] = memory[4] + memory[2] # critic target = gae + value

        for i in range(len(memory)):
            memory[i].share_memory_()
        # state, action, value, logprob, advantages, returns aa aaAa
        queue.put(memory + [avg_reward, avg_length])
