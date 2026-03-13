import numpy as np
from map_env import MapEnvironment

class ParticleFilter:
    def __init__(self, env, N, sigma=0.05, sigma_s=50):
        self.env     = env
        self.N       = N
        self.sigma   = sigma    # sigma for motion noise
        self.sigma_s = sigma_s  # sigma for sensor noise

        # initialise N particles uniformly across valid map area
        self.particles = np.column_stack([
            np.random.uniform(env.x_min + env.margin, env.x_max - env.margin, N),
            np.random.uniform(env.y_min + env.margin, env.y_max - env.margin, N)
        ])

        # all particles start with equal weight
        self.weights = np.ones(N) / N

    def update_weights(self, z):
        # score each particle by comparing its patch to observation
        for i in range(self.N):
            x, y = self.particles[i]
            if self.env.in_bounds(x, y):
                ref = self.env.get_patch(x, y)
                # skip malformed patches from edge cases
                if ref.shape != z.shape:
                    self.weights[i] = 0.0
                    continue
                mse = np.mean((z - ref) ** 2)
                self.weights[i] = np.exp(-mse / (2 * self.sigma_s ** 2))
            else:
                # particle outside map gets zero weight
                self.weights[i] = 0.0

        # normalize so weights sum to 1
        total = self.weights.sum()
        if total > 0:
            self.weights /= total
        else:
            self.weights = np.ones(self.N) / self.N

    # low variance resampling (Table 4.4, Thrun et al.)
    def resample(self):
        new_particles = np.empty_like(self.particles)
        r = np.random.uniform(0, 1 / self.N)
        c = self.weights[0]
        i = 0
        for m in range(self.N):
            U = r + m * (1 / self.N)
            while U > c:
                i += 1
                c += self.weights[i]
            new_particles[m] = self.particles[i]
        self.particles = new_particles
        # reset weights to equal after resampling
        self.weights = np.ones(self.N) / self.N

    def move(self, dx, dy):
        # apply control plus noise to all particles at once
        noise = np.random.normal(0, self.sigma, self.particles.shape)
        self.particles += np.array([dx, dy]) + noise

        # clamp to valid map area
        self.particles[:, 0] = np.clip(self.particles[:, 0],
                                        self.env.x_min + self.env.margin,
                                        self.env.x_max - self.env.margin)
        self.particles[:, 1] = np.clip(self.particles[:, 1],
                                        self.env.y_min + self.env.margin,
                                        self.env.y_max - self.env.margin)

    def estimate(self):
        # weighted mean of all particles as position estimate
        x_est = np.average(self.particles[:, 0], weights=self.weights)
        y_est = np.average(self.particles[:, 1], weights=self.weights)
        return x_est, y_est

    def error(self, true_x, true_y):
        # distance between weighted estimate and true position
        x_est, y_est = self.estimate()
        return np.sqrt((x_est - true_x) ** 2 + (y_est - true_y) ** 2)