Image-Based Particle Filter for Drone Localization

A Monte Carlo Localization (MCL) implementation that estimates a drone's position over a known aerial map using downward-facing camera images.

========================================================

Requirements
pip install opencv-python numpy matplotlib

========================================================

Usage

- Single Simulation
Set GRID_SEARCH = False in main.py and run:

python main.py

The simulation runs for K steps. At each step, a visualization is saved to 'output/' and the program pauses. Press Enter to advance to the next step.

- Grid Search

Set GRID_SEARCH = True in main.py and run:

python main.py

Runs two comparisons: varying particle count N and varying observation noise sigma_obs. Press Enter between each run. Results are saved to output/grid_N.png and output/grid_sigma_obs.png.

==========================================================

Parameters

Parameter   Description                        

SEED        Random seed. Set to None for random results 
MAP_PATH    Map to use for single simulation   
N           Number of particles                
K           Number of time steps               
SIGMA       Motion noise standard deviation    
SIGMA_S     Sensor model noise standard deviation 
SIGMA_OBS   Observation noise standard deviation 

=========================================================

Output

- output/single_step_XX.png — visualization at each time step (single simulation)
- output/error_plot.png — error over time (single simulation)
- output/grid_N.png — error curves for different N values
- output/grid_sigma_obs.png — error curves for different observation noise levels