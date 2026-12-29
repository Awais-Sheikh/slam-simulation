"""Run slam.py on 20 random seeds and summarise the results."""
import csv, os, re, subprocess, sys, tempfile
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
rows = []
for seed in range(1, 21):
    out = subprocess.run([sys.executable, os.path.join(here, "slam.py"), "--seed", str(seed), "--no-show"],
                         cwd=tempfile.mkdtemp(), env={**os.environ, "MPLBACKEND": "Agg"},
                         capture_output=True, text=True, check=True).stdout
    values = [float(v) for v in re.findall(r": ([\d.]+)", out)]
    rows.append([seed] + values[2:])
    print(rows[-1])

with open(os.path.join(here, "evaluation.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "explored_percent", "slam_error", "odometry_error"])
    w.writerows(rows)

a = np.array(rows)
print(f"Mean error: SLAM {a[:, 2].mean():.2f}, odometry {a[:, 3].mean():.2f}")
print(f"Median SLAM error: {np.median(a[:, 2]):.2f}")
print(f"Runs with SLAM error under 2 cells: {(a[:, 2] < 2).sum()}/20")
print(f"Runs where SLAM beat odometry: {(a[:, 2] < a[:, 3]).sum()}/20")
