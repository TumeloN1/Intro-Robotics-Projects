# Particle Filter Localization

Monte Carlo localization system for estimating a robot pose in SE(2) using noisy odometry and LiDAR observations.

## What It Implements

- Random particle initialization over free poses in the environment.
- Motion update by composing each particle with noisy odometry.
- Measurement likelihood from squared error between real and simulated LiDAR ranges.
- Weighted resampling using normalized particle likelihoods.
- Best-pose estimation by averaging particles near the mean pose to reduce outlier effects.

## Project Structure

```text
particle_filter/
  particle_filter.py   # Core particle filter implementation
  lidar_sim.py         # Simulated LiDAR readings from wall geometry
  geometry.py          # SE(2) pose operations
  run_pf.py            # Scenario runner and visualization entrypoint
  unit_tests.py        # Local unit tests
config/                # Maze/world configuration
data/                  # Recorded LiDAR, odometry, and pose traces
worlds/                # Webots world files
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Tests

From this project directory:

```bash
cd particle_filter
python unit_tests.py
```

Locally verified result:

```text
Ran 8 tests in 0.000s
OK
```

## Run the Scenario

```bash
cd particle_filter
python run_pf.py
```

The scenario uses the recorded `maze_world1` odometry, LiDAR, and pose traces. Webots is required for full simulator workflows, but the particle filter logic and unit tests run directly in Python.
