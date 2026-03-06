from globals import *
from graph import Graph

from model import ActorCritic

def train(modelcpu, queue):
    gpu = torch.device('cuda')
    cpu = torch.device('cpu')

    graph = Graph(['Actor Loss', 'Critic Loss', 'Total Reward', 'Avg. Game Length', 'Actor Clip Frac.', 'Critic Clip Frac.'], (3, 2))
    memory = Memory()
    mse = nn.MSELoss()

    model = ActorCritic().to(gpu)
    aoptimizer = torch.optim.Adam(params = model.actor.parameters(), lr = settings['lr'])
    coptimizer = torch.optim.Adam(params = model.critic.parameters(), lr = settings['critic_lr'])
    epochs = aloss = closs = avgreward = avglength = adds = aclip = cclip = 0

    while True:
        while not queue.empty() or memory.size() < settings['rollout']:
            data = queue.get()
            avglength += data.pop()
            avgreward += data.pop()
            adds += 1

            for i in range(len(data)):
                data[i] = data[i].to(gpu)
            memory.add(data)

        epochs += 1

        for epoch in range(settings['train_epochs']):
            sample = memory()
            for batch in sample:
                states, actions, old_values, old_logprobs, advantages, returns = batch
                preds, values = model(states)

                critic1 = (returns - values).pow(2)
#                critic2 = (returns - old_values - torch.clip(values - old_values, -settings['critic_clip'], settings['critic_clip'])).pow(2)
#                mx = torch.max(critic1, critic2)
#                CRITIC_LOSS = mx.mean()
                CRITIC_LOSS = critic1.mean()

                coptimizer.zero_grad()
                CRITIC_LOSS.backward()
                coptimizer.step()

#                cclip += ((mx == critic2) * ~(mx == critic1)).sum().detach().item()

                dist = Categorical(preds)
                logprobs = dist.log_prob(actions)
                entropy = dist.entropy()

                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)
                ratios = torch.exp(logprobs - old_logprobs)
                surr1 = ratios * advantages
                surr2 = torch.clip(ratios, 1 - settings['clip'], 1 + settings['clip']) * advantages

                mn = torch.min(surr1, surr2)
                aclip += ((mn == surr2) * ~(surr1 == mn)).sum().detach().item()

                ACTOR_LOSS = -(mn + entropy * settings['entropy']).mean()

                aoptimizer.zero_grad()
                ACTOR_LOSS.backward()
                nn.utils.clip_grad_norm_(model.actor.parameters(), settings['grad_norm'])
                aoptimizer.step()

                aloss += ACTOR_LOSS.detach().item()
                closs += CRITIC_LOSS.detach().item()

        if epochs % settings['debug_freq'] == 0:
            div = settings['debug_freq'] * settings['train_epochs'] * memory.size() / settings['batch_size']
            graph.data[0].append(aloss / div)
            graph.data[1].append(closs / div)
            graph.data[4].append(aclip / div / memory.size())
            graph.data[5].append(cclip / div / memory.size())
            if adds > 0:
                graph.data[2].append(avgreward / adds)
                graph.data[3].append(avglength / adds)
            graph.update()

            aloss = closs = avgreward = avglength = adds = aclip = cclip = 0

        modelcpu.load_state_dict(model.state_dict())
        memory.clear()

        if epochs % 10 == 0:
            save(model, 'Temp/Temp' + str(epochs))
            save(model)

class Memory:
    def __init__(self):
        self.buffer = []

    def __call__(self):
        for pos in range(0, self.size(), settings['batch_size']):
            yield [i[pos: pos + settings['batch_size']] for i in self.buffer]

    def add(self, vals):
        if not self.buffer:
            self.buffer = list(vals)
        else:
            for i in range(len(self.buffer)):
                self.buffer[i] = torch.cat((self.buffer[i], vals[i]))

    def clear(self):
        self.buffer.clear()

    def size(self):
        if not self.buffer:
            return -1
        return len(self.buffer[0])
