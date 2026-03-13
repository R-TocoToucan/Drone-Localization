import os
import numpy as np
import matplotlib.pyplot as plt
from map_env import MapEnvironment
from drone_sim import DroneSimulator
from particle_filter import ParticleFilter

# create output directory if it doesn't exist
os.makedirs("./output", exist_ok=True)

# parameters
SEED        = 1
MAP_PATH    = "./maps/BayMap.png"
N           = 500    # number of particles
K           = 20     # number of time steps
SIGMA       = 0.05   # motion noise
SIGMA_S     = 30     # sensor noise
SIGMA_OBS   = 10     # observation noise
GRID_SEARCH = False  # set to True to run grid search

env1 = MapEnvironment("./maps/BayMap.png")
env2 = MapEnvironment("./maps/CityMap.png")
env3 = MapEnvironment("./maps/MarioMap.png")

np.random.seed(SEED)

def run_simulation(env, N, sigma_s, sigma_obs, K, label="", save_steps=False):
    sim = DroneSimulator(env, sigma=SIGMA, sigma_obs=sigma_obs)
    pf  = ParticleFilter(env, N=N, sigma=SIGMA, sigma_s=sigma_s)
    errors = []

    for step in range(K):
        # 1. observe
        z = sim.observe()

        # 2. update weights
        pf.update_weights(z)

        # 3. compute error before resampling
        e = pf.error(sim.x, sim.y)
        errors.append(e)

        # 4. resample
        pf.resample()

        # 5. sample control
        dx, dy = sim.sample_control()

        # 6. move drone
        sim.move(dx, dy)

        # 7. move particles
        pf.move(dx, dy)

        print(f"  Step {step+1}: drone=({sim.x:.2f},{sim.y:.2f})  error={e:.3f}")

        # 8. visualise and save every step
        if save_steps:
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(env.map_array.astype(np.uint8))

            # draw particles, size proportional to weight
            weights_normalised = pf.weights / pf.weights.max()
            for i, (px, py) in enumerate(pf.particles):
                col, row = env.world_to_pixel(px, py)
                circle = plt.Circle((col, row), radius=3 + weights_normalised[i] * 8,
                                    color='cyan', alpha=0.5)
                ax.add_patch(circle)

            # draw true drone position
            dcol, drow = env.world_to_pixel(sim.x, sim.y)
            ax.plot(dcol, drow, 'ro', markersize=10, label='true position')

            # draw estimated position
            x_est, y_est = pf.estimate()
            ecol, erow = env.world_to_pixel(x_est, y_est)
            ax.plot(ecol, erow, 'y*', markersize=12, label='estimate')

            ax.set_title(f"Step {step+1} / {K}  —  error={e:.3f} units")
            ax.legend()
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(f"./output/{label}_step_{step+1:02d}.png", dpi=100, bbox_inches='tight')
            plt.close()

            input("Press Enter to continue...")

    return errors


if GRID_SEARCH:
    # grid search over N and sigma_obs
    N_values         = [100, 200, 500]
    sigma_obs_values = [0, 10, 20]

    # plot 1: vary N, fixed sigma_obs=0
    plt.figure(figsize=(10, 5))
    for n in N_values:
        print(f"\nRunning N={n}, sigma_obs=0...")
        errors = run_simulation(env1, N=n, sigma_s=SIGMA_S, sigma_obs=0, K=K, label=f"N{n}")
        plt.plot(range(1, K+1), errors, marker='o', markersize=3, label=f"N={n}")
        input("Press Enter to continue...")
    plt.xlabel("Time step")
    plt.ylabel("Error (world units)")
    plt.title("Effect of particle count N on localization error")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./output/grid_N.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("\nSaved grid_N.png")
    input("Press Enter to continue to sigma_obs comparison...")

    # plot 2: vary sigma_obs, fixed N=500
    plt.figure(figsize=(10, 5))
    for sigma_obs in sigma_obs_values:
        print(f"\nRunning N=500, sigma_obs={sigma_obs}...")
        errors = run_simulation(env1, N=500, sigma_s=SIGMA_S, sigma_obs=sigma_obs, K=K,
                                label=f"sobs{sigma_obs}")
        plt.plot(range(1, K+1), errors, marker='o', markersize=3, label=f"sigma_obs={sigma_obs}")
        input("Press Enter to continue...")
    plt.xlabel("Time step")
    plt.ylabel("Error (world units)")
    plt.title("Effect of observation noise on localization error")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./output/grid_sigma_obs.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("\nSaved grid_sigma_obs.png")

else:
    # single simulation
    print(f"Running single simulation: N={N}, K={K}, SIGMA_S={SIGMA_S}, SIGMA_OBS={SIGMA_OBS}")
    errors = run_simulation(env1, N=N, sigma_s=SIGMA_S, sigma_obs=SIGMA_OBS, K=K,
                            label="single", save_steps=True)

    # plot error over time
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, K+1), errors, marker='o')
    plt.xlabel("Time step")
    plt.ylabel("Error (world units)")
    plt.title("Particle filter position error over time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./output/error_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    print(f"\nMean error: {np.mean(errors):.3f}  Final error: {errors[-1]:.3f}")