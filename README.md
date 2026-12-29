# 2D SLAM and Autonomous Exploration (Simulation)

## Problem
A robot in an unknown room must build a map and estimate its own position while its motion is noisy.

## Method
- Simulated 2D world and 90-beam lidar with noise (NumPy).
- Occupancy grid mapping with log-odds.
- Scan matching to correct odometry drift.
- A* (uniform cost) search to the nearest unexplored edge (frontier).

## How to run
```bash
pip install -r requirements.txt
python slam.py              # or: python slam.py --seed 2
```

## Results (20 random seeds)
| Measure | Value |
|---|---|
| Mean position error with SLAM | 3.40 cells |
| Mean position error with odometry only | 11.79 cells |
| Median SLAM error | 2.08 cells |
| Runs where SLAM beat odometry | 20 / 20 |
| Runs with SLAM error under 2 cells | 9 / 20 |

Per-seed values: [evaluation.csv](evaluation.csv). Reproduce with `python evaluate.py`.

![Result for seed 1](slam_result.png)

## Limitations
- Simple simulation, not ROS2 or a real robot.
- No loop closure: in some runs the scan matcher drifts and the error becomes large.

## Credits
Code written with AI assistance.
