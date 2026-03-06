import pygame
from Box2D.b2 import world, polygonShape, circleShape, staticBody, dynamicBody

from math import pi, cos, sin

import torch
import torch.nn as nn

def draw_polygon(polygon, body, fixture, win, color = (0, 0, 0, 255)):
    vertices = [(body.transform * v) for v in polygon.vertices]
#    vertices = [(v[0], HEIGHT - v[1]) for v in vertices]
    vertices = [((v[0] + WIDTH2) * PPL, (v[1] + HEIGHT2) * PPL) for v in vertices]
    pygame.draw.polygon(win, color, vertices)
polygonShape.draw = draw_polygon

def draw_circle(circle, body, fixture, win):
    position = body.transform * circle.pos
#    position = (position[0], HEIGHT - position[1])
    position = ((position[0] + WIDTH2) * PPL, (position[1] + HEIGHT2) * PPL)
    pygame.draw.circle(win, (200, 200, 200, 255), [int(i) for i in position], int(circle.radius * PPL))
circleShape.draw = draw_circle

PPL = 20
TARGET_FPS = 60
TIME_STEP = 1.0 / TARGET_FPS

WIDTH, HEIGHT = 1280, 720
WIDTH2, HEIGHT2 = WIDTH / 2 / PPL, HEIGHT / 2 / PPL
DWIDTH, DHEIGHT = WIDTH2 * 2 ** 0.5, HEIGHT2 * 2 ** 0.5

def CosSin(x):
    return torch.FloatTensor([cos(x), sin(x)])

class Environment:
    input_dim = 15
    output_dim = 4

    def __init__(self, vis):
        self.vis = vis
        if vis:
            self.win = pygame.display.set_mode((WIDTH, HEIGHT), 0, 32)
            pygame.display.set_caption('Competetive AI')
            self.clock = pygame.time.Clock()
        self.setup()
        self.reset()

    def setup(self):
        self.color = {}
        self.world = world(gravity = (0, 0)) #, doSleep = True)

        self.world.CreateStaticBody(position = (0, -HEIGHT2), shapes = polygonShape(box = (WIDTH2, 0.25)))
        self.world.CreateStaticBody(position = (0, HEIGHT2), shapes = polygonShape(box = (WIDTH2, 0.25)))
        self.world.CreateStaticBody(position = (-WIDTH2, 0), shapes = polygonShape(box = (0.25, HEIGHT2)))
        self.world.CreateStaticBody(position = (WIDTH2, 0), shapes = polygonShape(box = (0.25, HEIGHT2)))

        self.goal2 = self.world.CreateStaticBody(position = (-WIDTH2 + 0.05, 0), shapes = polygonShape(box = (0.25, HEIGHT2 / 3)))

        self.ball = self.world.CreateDynamicBody(position = (0, 0)).CreateCircleFixture(radius = 1.5, density = 0.5, friction = 0.1, restitution = 0.8).body
        self.car1 = self.world.CreateDynamicBody(position = ( WIDTH2 / 2, 0), angle = pi).CreatePolygonFixture(box = (1.2, 0.8), density = 1.0, friction = 20, restitution = 0.1).body

        self.color[self.car1] = (255, 0, 0, 255)
        self.color[self.goal2] = (0, 0, 255, 255)

        self.ball.bullet = True

    def reset(self):
        self.ball.position = (0, 0)
        self.ball.angle = 0
        self.car1.position = ( -WIDTH2 / 2, (torch.rand((1, )).item() - 0.5) * HEIGHT2 / 2 * 3 )
        self.car1.angle = pi

        self.ball.linearVelocity = (0, 0)
        self.car1.linearVelocity = (0, 0)

        self.ball.angularVelocity = 0
        self.car1.angularVelocity = 0

        self.last_car_dist = (self.car1.position - self.ball.position).length

        self.world.Step(TIME_STEP, 10, 10)
        self.ticks = 0

        return self.get_state()

    def get_reward(self):
        car = self.car1
        ball = self.ball

        dist = (car.position - ball.position).length
        reward = (self.last_car_dist - dist) * 0.02
        if reward < 0:
            reward *= 0.8
        self.last_car_dist = dist

        return reward

    def _get_state(self):
        car = self.car1
        state = torch.zeros((1, 1, Environment.input_dim))

        delta = self.ball.position - car.position
        state[0, 0, :2] = torch.tensor(self.ball.position / WIDTH2)
        state[0, 0, 2:4] = torch.tensor(self.ball.linearVelocity / 20)
        state[0, 0, 4:5] = self.ball.linearVelocity.length / 28
        state[0, 0, 5:7] = torch.tensor(delta / WIDTH2)
        state[0, 0, 7:8] = delta.length / DWIDTH

        state[0, 0, 8:10] = torch.tensor(car.position / WIDTH2)
        state[0, 0, 10:12] = torch.tensor(car.linearVelocity / 20)
        state[0, 0, 12:13] = car.linearVelocity.length / 28
        state[0, 0, 13:15] = CosSin(car.angle + pi / 2)

        return state

    def get_state(self):
        return self._get_state()

    action_map = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    def step(self, action):
        action = __class__.action_map[action]

        f = self.car1.GetWorldVector(localVector = (50 * action[0], 0.0))
        self.car1.linearVelocity = f
        self.car1.angle += 0.3 * action[1]
        self.car1.angularVelocity = 0

        goal = 0
        for contact in self.ball.contacts:
            if contact.other == self.goal2:
                goal = 1

        if self.vis:
            pygame.event.get()
            self.win.fill((100, 100, 100, 255))
            for body in self.world.bodies:
                if body in self.color:
                    for fixture in body.fixtures:
                        fixture.shape.draw(body, fixture, self.win, self.color[body])
                else:
                    for fixture in body.fixtures:
                        fixture.shape.draw(body, fixture, self.win)

        self.world.Step(TIME_STEP, 10, 10)
        self.ticks += 1

        if self.vis:
            pygame.display.flip()
            self.clock.tick(TARGET_FPS / 2)

        done = (goal != 0) or (self.ticks >= 512)
        return self.get_state(), goal * 10, done

if __name__ == '__main__':
    env = Environment(True)
    for i in range(1024):
        env.step([1, 0], [-1, 0.1])
