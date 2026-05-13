# CS3630 Robotics and Perception Projects

Unified repository for my Georgia Tech CS3630 projects, covering RGB-D perception, probabilistic localization, sampling-based motion planning, and imitation learning for continuous control.

## Projects

| Project | Focus | Key techniques |
| --- | --- | --- |
| [RGB-D Tabletop Instance Segmentation](projects/lab1-rgbd-segmentation) | Robot perception | RANSAC plane fitting, SVD refinement, foreground extraction, DBSCAN, Lab color features |
| [Particle Filter Localization](projects/lab2-particle-filter-localization) | State estimation | SE(2) motion updates, noisy odometry, simulated LiDAR likelihoods, weighted resampling |
| [RRT* Motion Planning](projects/lab3-rrt-star-planning) | Planning and control | Goal-biased sampling, collision checking, RRT* rewiring, recursive path smoothing, Webots execution |
| [Behavior Cloning](projects/lab4-behavior-cloning) | Imitation learning | PyTorch MLP policies, replay buffers, rollout collection, MuJoCo/Gymnasium evaluation |

## Highlights

- Implemented an RGB-D tabletop segmentation pipeline combining 3D geometry and color features.
- Built a particle filter with 2,000 particles for robot pose estimation from odometry and LiDAR.
- Implemented RRT* planning across three maze maps; local grader reported `60/60`.
- Trained a PyTorch behavior cloning policy for MuJoCo Ant-v4, reaching `4.6k+` return against a `4.71k` expert demonstration return.

## Repository Layout

```text
projects/
  lab1-rgbd-segmentation/
  lab2-particle-filter-localization/
  lab3-rrt-star-planning/
  lab4-behavior-cloning/
```

Each project directory contains its own README with setup notes, run commands, and implementation details.

## Notes

Large generated artifacts are intentionally omitted, including virtual environments, model checkpoints, rendered videos, IDE metadata, Webots installers, and course handouts. Lightweight configs, source code, tests, and selected result CSVs are included where useful for reproducibility.
