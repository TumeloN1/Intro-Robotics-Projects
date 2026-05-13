# RRT* Motion Planning

Sampling-based motion planning project for finding and smoothing collision-free paths through maze environments, with optional Webots robot execution.

## What It Implements

- In-bound and obstacle-intersection checks for maze maps.
- Goal-biased node sampling and bounded steering.
- RRT* parent selection and near-neighbor rewiring.
- Goal rewiring and descendant cost propagation after path improvements.
- Recursive path smoothing for shorter collision-free paths.
- Webots path-following controller for differential-drive execution.

## Project Structure

```text
controllers/
  rrt_controller/
    rrt.py             # RRT* search loop
    map.py             # Map, collision, rewiring, and smoothing logic
    localtests.py      # Local grader-style tests
    maps/              # Maze JSON maps
    paths/             # Reference paths for smoothing tests
  supervisor_controller/
worlds/                # Webots maze worlds
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Local Tests

The local tests assume they are launched from the RRT controller directory:

```bash
cd controllers/rrt_controller
python localtests.py helpers
python localtests.py smoothing
python localtests.py rrt_star
```

Locally verified results:

```text
helpers: 20/20
smoothing: 20/20
rrt_star: 60/60
```

## Run Planner Visualization

```bash
cd controllers/rrt_controller
python rrt.py
```

For full robot execution, open the corresponding Webots world and run the controller in `controllers/rrt_controller/rrt_controller.py`.
