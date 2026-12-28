"""2D SLAM and A* exploration in a simulated indoor world (NumPy only)."""
import argparse
import heapq

import matplotlib.pyplot as plt
import numpy as np

N, MAX_RANGE = 80, 25.0
ANGLES = np.linspace(-np.pi, np.pi, 90, endpoint=False)
STEPS = np.arange(0.5, MAX_RANGE, 0.25)


def make_world():
    w = np.zeros((N, N), bool)
    w[[0, -1], :] = w[:, [0, -1]] = True
    w[25, 1:50] = w[55, 30:79] = w[25:42, 62] = True
    w[10:16, 30:36] = w[38:45, 20:27] = w[65:71, 55:62] = w[66:72, 15:22] = True
    return w


def lidar(world, pose, rng):
    """Range for each beam, measured from the TRUE pose, with sensor noise."""
    a = pose[2] + ANGLES[:, None]
    x = np.clip((pose[0] + STEPS * np.cos(a)).astype(int), 0, N - 1)
    y = np.clip((pose[1] + STEPS * np.sin(a)).astype(int), 0, N - 1)
    hit = world[y, x]
    r = np.where(hit.any(1), STEPS[hit.argmax(1)], MAX_RANGE)
    return np.where(r < MAX_RANGE, r + rng.normal(0, 0.1, r.size), r)


def update_map(grid, pose, r):
    """Occupancy grid mapping with log-odds."""
    a = pose[2] + ANGLES[:, None]
    free = STEPS < (r[:, None] - 0.5)
    x = (pose[0] + STEPS * np.cos(a)).astype(int)[free]
    y = (pose[1] + STEPS * np.sin(a)).astype(int)[free]
    cells = np.unique(np.clip(np.stack([y, x]), 0, N - 1), axis=1)
    grid[cells[0], cells[1]] -= 0.4
    hit = r < MAX_RANGE
    a, r = pose[2] + ANGLES[hit], r[hit] + 0.1
    x = np.clip((pose[0] + r * np.cos(a)).astype(int), 0, N - 1)
    y = np.clip((pose[1] + r * np.sin(a)).astype(int), 0, N - 1)
    np.add.at(grid, (y, x), 0.9)
    np.clip(grid, -5, 5, out=grid)


def scan_match(grid, guess, r):
    """Search near the odometry guess for the pose that best fits the map."""
    offsets = np.array([(dx, dy, dt)
                        for dx in np.linspace(-0.6, 0.6, 7)
                        for dy in np.linspace(-0.6, 0.6, 7)
                        for dt in np.linspace(-0.06, 0.06, 7)])
    poses = guess + offsets
    hit = r < MAX_RANGE
    a = poses[:, 2:3] + ANGLES[hit]
    d = r[hit] + 0.1
    x = np.clip((poses[:, 0:1] + d * np.cos(a)).astype(int), 0, N - 1)
    y = np.clip((poses[:, 1:2] + d * np.sin(a)).astype(int), 0, N - 1)
    penalty = 3 * np.abs(offsets[:, :2]).sum(1) + 30 * np.abs(offsets[:, 2])
    return poses[np.argmax(grid[y, x].sum(1) - penalty)]


def plan(grid, start):
    """A*/Dijkstra to the nearest reachable frontier (edge of unknown space)."""
    free, unknown = grid < -0.3, np.abs(grid) <= 0.3
    blocked = grid > 0.3
    for axis in (0, 1):
        for s in (1, -1):
            blocked |= np.roll(grid > 0.3, s, axis)
    near_unknown = np.zeros_like(free)
    for axis in (0, 1):
        for s in (1, -1):
            near_unknown |= np.roll(unknown, s, axis)
    queue, came, cost = [(0, start)], {start: None}, {start: 0}
    while queue:
        c, node = heapq.heappop(queue)
        if near_unknown[node] and c > 4:
            path = []
            while node != start:
                path.append(node)
                node = came[node]
            return path[::-1]
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (node[0] + dy, node[1] + dx)
            if not (0 <= nxt[0] < N and 0 <= nxt[1] < N):
                continue
            if not free[nxt] or blocked[nxt] or c + 1 >= cost.get(nxt, 1e9):
                continue
            cost[nxt], came[nxt] = c + 1, node
            heapq.heappush(queue, (c + 1, nxt))
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    world, grid = make_world(), np.zeros((N, N))
    true = np.array([8.5, 8.5, 0.0])
    est, odom = true.copy(), true.copy()
    update_map(grid, est, lidar(world, true, rng))
    path, tracks, errors = [], [], []
    for step in range(args.max_steps):
        if not path or grid[path[0]] > 0.3:
            path = plan(grid, (int(est[1]), int(est[0])))
            if not path:
                break
        ty, tx = path[0]
        dx, dy = tx + 0.5 - est[0], ty + 0.5 - est[1]
        dist = np.hypot(dx, dy)
        turn = (np.arctan2(dy, dx) - est[2] + np.pi) % (2 * np.pi) - np.pi
        move = min(dist, 1.0)
        # the real robot slips: its true motion differs from the command
        heading = true[2] + turn + rng.normal(0, 0.02)
        d = move + rng.normal(0, 0.08)
        new = true[:2] + d * np.array([np.cos(heading), np.sin(heading)])
        if not world[int(new[1]), int(new[0])]:
            true[:2] = new
        true[2] = heading
        for p in (odom, est):
            p[2] += turn
            p[:2] += move * np.array([np.cos(p[2]), np.sin(p[2])])
        r = lidar(world, true, rng)
        est = scan_match(grid, est, r)
        update_map(grid, est, r)
        if np.hypot(tx + 0.5 - est[0], ty + 0.5 - est[1]) < 0.7:
            path.pop(0)
        tracks.append((true[:2].copy(), est[:2].copy(), odom[:2].copy()))
        errors.append((np.linalg.norm(true[:2] - est[:2]),
                       np.linalg.norm(true[:2] - odom[:2])))

    e = np.array(errors).mean(0)
    text = (f"Seed: {args.seed}\nSteps: {len(errors)}\n"
            f"Map explored: {100 * (np.abs(grid) > 0.3).mean():.1f}%\n"
            f"Mean position error with SLAM: {e[0]:.2f} cells\n"
            f"Mean position error odometry only: {e[1]:.2f} cells\n")
    print(text)
    with open("results.txt", "w") as f:
        f.write(text)
    t = np.array(tracks)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(world, cmap="Greys", origin="lower")
    for i, (label, color) in enumerate([("true", "g"), ("SLAM", "b"), ("odometry", "r")]):
        ax[0].plot(t[:, i, 0], t[:, i, 1], color, label=label, lw=1)
    ax[0].set_title("World and robot paths")
    ax[0].legend()
    ax[1].imshow(1 / (1 + np.exp(-grid)), cmap="Greys", origin="lower")
    ax[1].set_title("Map built by the robot")
    plt.tight_layout()
    plt.savefig("slam_result.png", dpi=150)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
