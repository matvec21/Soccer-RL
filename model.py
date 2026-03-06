from env import *

class Actor(nn.Module):
    def __init__(self):
        super().__init__()

        self.lin1 = nn.Linear(Environment.input_dim, 256)
        self.lin2 = nn.Linear(256, 128)
        self.actor = nn.Linear(128, Environment.output_dim)
        self.relu = nn.LeakyReLU()
        self.softmax = nn.Softmax(-1)

    def forward(self, x):
        x = self.relu(self.lin1(x))
        x = self.relu(self.lin2(x))
        actor = self.softmax(self.actor(x))
        return actor.squeeze()

class Critic(nn.Module):
    def __init__(self):
        super().__init__()

        self.lin1 = nn.Linear(Environment.input_dim, 256)
        self.lin2 = nn.Linear(256, 128)
        self.value = nn.Linear(128, 1)
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        x = self.relu(self.lin1(x))
        x = self.relu(self.lin2(x))
        value = self.value(x)
        return value.squeeze()

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Actor()
        self.critic = Critic()

    def forward(self, x):
        return self.actor(x), self.critic(x)
