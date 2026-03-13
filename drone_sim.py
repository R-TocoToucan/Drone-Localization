import numpy as np
from map_env import MapEnvironment

class DroneSimulator:
    def __init__(self, env, sigma=0.05, sigma_obs=0.0):
        self.env   = env
        self.sigma = sigma
        # observation noise
        self.sigma_obs = sigma_obs

        # generate random valid starting position
        while True:
            x = np.random.uniform(env.x_min + env.margin, env.x_max - env.margin)
            y = np.random.uniform(env.y_min + env.margin, env.y_max - env.margin)
            if env.in_bounds(x, y):
                self.x = x
                self.y = y
                break

    def observe(self):
        # return camera image at true drone position
        patch = self.env.get_patch(self.x, self.y)
        return patch + np.random.normal(0, self.sigma_obs, patch.shape)
    
    def sample_control(self):
        # sample random unit vector where dx^2+dy^2=1, reject if it moves drone off map
        while True:
            theta = np.random.uniform(0, 2 * np.pi)
            dx = np.cos(theta)
            dy = np.sin(theta)
            if self.env.in_bounds(self.x + dx, self.y + dy):
                return dx, dy
    
    def move(self, dx, dy):
        # apply intended control plus motion noise
        self.x += dx + np.random.normal(0, self.sigma)
        self.y += dy + np.random.normal(0, self.sigma)

        # clamp to valid map area in case noise pushed drone out of bounds
        self.x = np.clip(self.x, self.env.x_min + self.env.margin, self.env.x_max - self.env.margin)
        self.y = np.clip(self.y, self.env.y_min + self.env.margin, self.env.y_max - self.env.margin)

    
    