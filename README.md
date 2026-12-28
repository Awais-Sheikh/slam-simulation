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

## Results
| Seed | Map explored | Error with SLAM (cells) | Error odometry only (cells) |
|---|---|---|---|
| 1 | 97.7% | 0.99 | 10.21 |
| 2 | 82.5% | 0.86 | 16.18 |
| 3 | 99.1% | 16.90 | 22.61 |

![Result for seed 1](slam_result.png)

## Limitations
- Simple simulation, not ROS2 or a real robot.
- No loop closure: with seed 3 the scan matcher loses track and the error becomes large.

## Credits
Code written with AI assistance.
