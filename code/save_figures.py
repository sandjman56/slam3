"""
Generate and save all figures needed for the HW3 report.
Run from the code/ directory:
    uv run python save_figures.py
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import scipy.linalg
from scipy.sparse import csr_matrix

from solvers import solve
from utils import devectorize_state, vectorize_state

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

REPEATS = 5


def fig_path(name):
    return os.path.join(FIGURES_DIR, name)


# ── reuse create_linear_system from linear.py ──────────────────────────────
def build_linear_system(odoms, observations, sigma_odom, sigma_observation,
                        n_poses, n_landmarks):
    n_odom = len(odoms)
    n_obs = len(observations)
    M = (n_odom + 1) * 2 + n_obs * 2
    N = n_poses * 2 + n_landmarks * 2
    A = np.zeros((M, N))
    b = np.zeros((M,))
    sqrt_inv_odom = np.linalg.inv(scipy.linalg.sqrtm(sigma_odom))
    sqrt_inv_obs = np.linalg.inv(scipy.linalg.sqrtm(sigma_observation))
    A[0:2, 0:2] = sqrt_inv_odom @ np.eye(2)
    b[0:2] = sqrt_inv_odom @ np.array([0.0, 0.0])
    for i in range(n_odom):
        row = 2 + 2 * i
        A[row:row+2, 2*i:2*i+2] = sqrt_inv_odom @ (-np.eye(2))
        A[row:row+2, 2*(i+1):2*(i+1)+2] = sqrt_inv_odom @ np.eye(2)
        b[row:row+2] = sqrt_inv_odom @ odoms[i]
    for k in range(n_obs):
        row = 2 * (n_odom + 1) + 2 * k
        i = int(observations[k, 0])
        j = int(observations[k, 1])
        obs = observations[k, 2:]
        A[row:row+2, 2*i:2*i+2] = sqrt_inv_obs @ (-np.eye(2))
        A[row:row+2, n_poses*2 + 2*j:n_poses*2 + 2*j+2] = sqrt_inv_obs @ np.eye(2)
        b[row:row+2] = sqrt_inv_obs @ obs
    return csr_matrix(A), b


# ── nonlinear helpers (copied from nonlinear.py) ───────────────────────────
def warp2pi(angle_rad):
    return angle_rad - 2 * np.pi * np.floor((angle_rad + np.pi) / (2 * np.pi))


def init_states(odoms, observations, n_poses, n_landmarks):
    traj = np.zeros((n_poses, 2))
    landmarks = np.zeros((n_landmarks, 2))
    mask = np.zeros(n_landmarks, dtype=bool)
    for i in range(len(odoms)):
        traj[i + 1] = traj[i] + odoms[i]
    for i in range(len(observations)):
        pi = int(observations[i, 0])
        li = int(observations[i, 1])
        if not mask[li]:
            mask[li] = True
            theta, d = observations[i, 2:]
            landmarks[li, 0] = traj[pi, 0] + d * np.cos(theta)
            landmarks[li, 1] = traj[pi, 1] + d * np.sin(theta)
    return traj, landmarks


def odometry_estimation(x, i):
    return x[2*(i+1):2*(i+1)+2] - x[2*i:2*i+2]


def bearing_range_estimation(x, i, j, n_poses):
    xi, yi = x[2*i], x[2*i+1]
    lx = x[n_poses*2 + 2*j]
    ly = x[n_poses*2 + 2*j + 1]
    dx, dy = lx - xi, ly - yi
    return np.array([np.arctan2(dy, dx), np.sqrt(dx**2 + dy**2)])


def compute_meas_obs_jacobian(x, i, j, n_poses):
    xi, yi = x[2*i], x[2*i+1]
    lx = x[n_poses*2 + 2*j]
    ly = x[n_poses*2 + 2*j + 1]
    dx, dy = lx - xi, ly - yi
    d2 = dx**2 + dy**2
    d = np.sqrt(d2)
    return np.array([
        [ dy/d2, -dx/d2, -dy/d2,  dx/d2],
        [-dx/d,  -dy/d,   dx/d,   dy/d ]
    ])


def build_nonlinear_system(x, odoms, observations, sigma_odom, sigma_observation,
                           n_poses, n_landmarks):
    n_odom = len(odoms)
    n_obs = len(observations)
    M = (n_odom + 1) * 2 + n_obs * 2
    N = n_poses * 2 + n_landmarks * 2
    A = np.zeros((M, N))
    b = np.zeros((M,))
    sqrt_inv_odom = np.linalg.inv(scipy.linalg.sqrtm(sigma_odom))
    sqrt_inv_obs = np.linalg.inv(scipy.linalg.sqrtm(sigma_observation))
    A[0:2, 0:2] = sqrt_inv_odom @ np.eye(2)
    b[0:2] = sqrt_inv_odom @ (np.array([0.0, 0.0]) - x[0:2])
    for i in range(n_odom):
        row = 2 + 2 * i
        predicted = odometry_estimation(x, i)
        A[row:row+2, 2*i:2*i+2] = sqrt_inv_odom @ (-np.eye(2))
        A[row:row+2, 2*(i+1):2*(i+1)+2] = sqrt_inv_odom @ np.eye(2)
        b[row:row+2] = sqrt_inv_odom @ (odoms[i] - predicted)
    for k in range(n_obs):
        row = 2 * (n_odom + 1) + 2 * k
        i = int(observations[k, 0])
        j = int(observations[k, 1])
        meas = observations[k, 2:]
        est = bearing_range_estimation(x, i, j, n_poses)
        J = compute_meas_obs_jacobian(x, i, j, n_poses)
        resid = np.array([warp2pi(meas[0] - est[0]), meas[1] - est[1]])
        A[row:row+2, 2*i:2*i+2] = sqrt_inv_obs @ J[:, 0:2]
        A[row:row+2, n_poses*2 + 2*j:n_poses*2 + 2*j+2] = sqrt_inv_obs @ J[:, 2:4]
        b[row:row+2] = sqrt_inv_obs @ resid
    return csr_matrix(A), b


# ── plotting helpers ───────────────────────────────────────────────────────
def save_spy(R, path):
    plt.figure(figsize=(6, 6))
    plt.spy(R)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  saved {path}")


def save_traj(traj, landmarks, gt_traj, gt_landmarks, path):
    plt.figure(figsize=(8, 6))
    plt.plot(gt_traj[:, 0], gt_traj[:, 1], 'b-', label='gt poses')
    plt.scatter(gt_landmarks[:, 0], gt_landmarks[:, 1], c='b', marker='+', label='gt landmarks')
    plt.plot(traj[:, 0], traj[:, 1], 'r-', label='poses')
    plt.scatter(landmarks[:, 0], landmarks[:, 1], s=30,
                facecolors='none', edgecolors='r', label='landmarks')
    plt.legend()
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  saved {path}")


# ── linear datasets ─────────────────────────────────────────────────────────
timing = {}

for dataset_name, data_path in [('linear', '../data/2d_linear.npz'),
                                 ('loop',   '../data/2d_linear_loop.npz')]:
    print(f"\n=== {dataset_name} ===")
    data = np.load(data_path)
    gt_traj = data['gt_traj']
    gt_landmarks = data['gt_landmarks']
    n_poses = len(gt_traj)
    n_landmarks = len(gt_landmarks)
    odoms = data['odom']
    observations = data['observations']
    sigma_odom = data['sigma_odom']
    sigma_landmark = data['sigma_landmark']

    A, b = build_linear_system(odoms, observations, sigma_odom, sigma_landmark,
                               n_poses, n_landmarks)

    timing[dataset_name] = {}
    solution = {}

    for method in ['lu', 'lu_colamd', 'qr', 'qr_colamd']:
        total = 0.0
        for _ in range(REPEATS):
            t0 = time.time()
            x, R = solve(A, b, method)
            total += time.time() - t0
        avg = total / REPEATS
        timing[dataset_name][method] = avg
        print(f"  {method}: {avg:.4f}s")
        solution[method] = (x, R)

    # Save spy plots for the linear (non-loop) dataset
    if dataset_name == 'linear':
        for method in ['lu', 'lu_colamd', 'qr', 'qr_colamd']:
            _, R = solution[method]
            save_spy(R, fig_path(f'spy_{method}.png'))

        # Save trajectory (all methods give same result; use default)
        x, _ = solve(A, b, 'default')
        traj, landmarks = devectorize_state(x, n_poses)
        save_traj(traj, landmarks, gt_traj, gt_landmarks,
                  fig_path('traj_linear.png'))

    # Save trajectory for loop dataset
    if dataset_name == 'loop':
        x, _ = solve(A, b, 'default')
        traj, landmarks = devectorize_state(x, n_poses)
        save_traj(traj, landmarks, gt_traj, gt_landmarks,
                  fig_path('traj_loop.png'))

        # Also save spy plots for loop dataset (lu + lu_colamd for comparison)
        for method in ['lu', 'lu_colamd']:
            _, R = solution[method]
            save_spy(R, fig_path(f'spy_{method}_loop.png'))

# ── nonlinear dataset ────────────────────────────────────────────────────────
print("\n=== nonlinear ===")
data = np.load('../data/2d_nonlinear.npz')
gt_traj = data['gt_traj']
gt_landmarks = data['gt_landmarks']
n_poses = len(gt_traj)
n_landmarks = len(gt_landmarks)
odom = data['odom']
observations = data['observations']
sigma_odom = data['sigma_odom']
sigma_landmark = data['sigma_landmark']

traj, landmarks = init_states(odom, observations, n_poses, n_landmarks)
save_traj(traj, landmarks, gt_traj, gt_landmarks, fig_path('nonlinear_before.png'))

x = vectorize_state(traj, landmarks)
for _ in range(10):
    A, b = build_nonlinear_system(x, odom, observations, sigma_odom, sigma_landmark,
                                  n_poses, n_landmarks)
    dx, _ = solve(A, b, 'default')
    x = x + dx
traj, landmarks = devectorize_state(x, n_poses)
save_traj(traj, landmarks, gt_traj, gt_landmarks, fig_path('nonlinear_after.png'))

# ── print timing summary ─────────────────────────────────────────────────────
print("\n=== Timing Summary (avg over 5 runs) ===")
print(f"{'Solver':<15} {'2d_linear (s)':<18} {'2d_linear_loop (s)'}")
for method in ['lu', 'lu_colamd', 'qr', 'qr_colamd']:
    t1 = timing['linear'][method]
    t2 = timing['loop'][method]
    print(f"{method:<15} {t1:<18.4f} {t2:.4f}")
