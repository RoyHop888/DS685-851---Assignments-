"""Small-window bundle adjustment with a sparse Jacobian."""

from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

root = Path("task1_vslam/full_slam/results")
source = root / "bundle_adjustment_inputs_0_20.npz"

with np.load(source) as d:
    K = d["K"]
    frame_ids = d["frame_ids"]
    rvecs = d["rvecs"]
    tvecs = d["tvecs"]
    points = d["landmark_positions"]
    obs_frames = d["observation_frames"]
    obs_ids = d["observation_landmarks"]
    obs_pixels = d["observation_pixels"]

window = np.array([18, 19, 20])
selected = np.isin(obs_frames, window)

f = obs_frames[selected]
ids = obs_ids[selected]
pixels = obs_pixels[selected]

# Keep landmarks observed in at least two window frames.
unique_ids, counts = np.unique(ids, return_counts=True)
eligible = unique_ids[counts == 3]

selected = np.isin(ids, eligible)
f, ids, pixels = f[selected], ids[selected], pixels[selected]

# Limit the first test to 120 well-observed landmarks.
eligible = np.sort(np.unique(ids))[:120]
selected = np.isin(ids, eligible)
f, ids, pixels = f[selected], ids[selected], pixels[selected]

assert len(eligible) >= 30

point_index = np.searchsorted(eligible, ids)
camera_index = f - 18

initial_points = points[eligible].copy()
initial_rvecs = rvecs[window - frame_ids[0]].copy()
initial_tvecs = tvecs[window - frame_ids[0]].copy()

# Optimize rotations of frames 19 and 20, translation of
# frame 20, and all selected landmarks.
# Fix frame 18's pose and frame 19's translation to
# remove the global pose and scale freedoms.
x0 = np.concatenate([
    initial_rvecs[2].ravel(),
    initial_tvecs[2].ravel(),
    initial_points.ravel()
])

def unpack(x):
    rv = initial_rvecs.copy()
    tv = initial_tvecs.copy()
    rv[2] = x[:3]
    tv[2] = x[3:6]
    pts = x[6:].reshape(-1, 3)
    return rv, tv, pts

def residual(x):
    rv, tv, pts = unpack(x)
    errors = np.empty((len(pixels), 2), dtype=np.float64)

    for c in range(3):
        mask = camera_index == c
        if not np.any(mask):
            continue
        projected, _ = cv2.projectPoints(
            pts[point_index[mask]],
            rv[c], tv[c], K, None
        )
        errors[mask] = (
            projected.reshape(-1, 2) - pixels[mask]
        )

    return errors.ravel()

# Sparse Jacobian: each observation depends on its landmark
# and, when unfixed, the corresponding camera parameters.
sparsity = lil_matrix((len(pixels) * 2, len(x0)), dtype=int)

for i, (c, p) in enumerate(zip(camera_index, point_index)):
    rows = slice(2 * i, 2 * i + 2)

    if c == 2:
        sparsity[rows, 0:6] = 1

    start = 6 + 3 * p
    sparsity[rows, start:start + 3] = 1

before = residual(x0).reshape(-1, 2)
before_rmse = np.sqrt(np.mean(np.sum(before**2, axis=1)))

result = least_squares(
    residual,
    x0,
    jac="2-point",
    jac_sparsity=sparsity.tocsr(),
    method="trf",
    x_scale="jac",
    loss="huber",
    f_scale=2.0,
    max_nfev=100,
    verbose=0
)

after = residual(result.x).reshape(-1, 2)
after_rmse = np.sqrt(np.mean(np.sum(after**2, axis=1)))

print("Window frames:", window.tolist())
print("Optimized landmarks:", len(eligible))
print("2D observations:", len(pixels))
print("Optimization variables:", len(x0))
print("Initial reprojection RMSE (px):", round(float(before_rmse), 5))
print("Final reprojection RMSE (px):", round(float(after_rmse), 5))
print("Optimizer status:", result.status)
print("Initial robust cost:", round(float(
    np.sum(np.where(
        np.abs(residual(x0)) <= 2.0,
        0.5 * residual(x0)**2,
        2.0 * np.abs(residual(x0)) - 2.0
    ))
), 6))
print("Final robust cost:", round(float(result.cost), 6))
print("Optimality:", result.optimality)
print("Active constraints:", np.unique(result.active_mask))
print("Parameter step norm:",
      float(np.linalg.norm(result.x - x0)))
print("Gradient norm:",
      float(np.linalg.norm(result.grad)))
print("Jacobian shape:", result.jac.shape)
print("Optimizer message:", result.message)
print("Function evaluations:", result.nfev)
print("Finite optimized parameters:", bool(np.isfinite(result.x).all()))

assert np.isfinite(result.x).all()
assert np.isfinite(after_rmse)
assert after_rmse < before_rmse, "Optimization did not reduce reprojection RMSE"

output = root / "local_ba_diagnostics_18_20.npz"
rv_final, tv_final, pts_final = unpack(result.x)

np.savez_compressed(
    output,
    frame_ids=window,
    landmark_ids=eligible,
    rvecs=rv_final,
    tvecs=tv_final,
    landmark_positions=pts_final,
    initial_rmse=before_rmse,
    final_rmse=after_rmse,
    optimizer_status=result.status
)

print("Saved:", output)
print("RESULT: PASS")
