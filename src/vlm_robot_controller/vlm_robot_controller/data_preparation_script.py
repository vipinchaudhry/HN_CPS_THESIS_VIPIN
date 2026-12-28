"""
Prepare SafeLLMRA-style reachability data from the driving and braking recordings.

For each recording:
  1. Keep the first odometry row for each `step`.
  2. Interpolate x, y and unwrapped yaw at t + 0.1 s.
  3. Build X_0T, U_full, X_1T and robot-frame movement.
  4. Evenly reduce the samples to the requested count. 
  # step 4 has been commented out, because it sometimes drops important data

The two recordings are processed independently. The final arrays are concatenated
with driving samples first and braking samples second.

Dependencies:
    python3 -m pip install numpy pandas scipy

Example:
    python3 data_preparation_script.py \
        --driving driving.csv \
        --braking braking.csv \
        --output-dir .

Outputs:
    X_0T_vipin.mat      contains variable X_0T,     shape (4, N)
    U_vipin.mat         contains variable U_full,   shape (2, N)
    X_1T_vipin.mat      contains variable X_1T,     shape (4, N)
    movement_vipin.mat  contains variable movement, shape (3, N)
"""

"""Prepare and deduplicate SafeLLMRA reachability data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

DT               = 0.1
REQUIRED_COLUMNS = {"time", "step", "x", "y", "yaw", "cmd_v", "cmd_w"}


def load_recording(csv_path: Path, label: str):
    """Convert one recording into map-frame and robot-frame sample arrays."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"{label} recording not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

    numeric_columns = ["time", "step", "x", "y", "yaw", "cmd_v", "cmd_w"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=numeric_columns).sort_values("time").reset_index(drop=True)

    if len(df) < 2:
        raise ValueError(f"{label}: not enough valid odometry rows.")

    times = df["time"].to_numpy(dtype=float)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{label}: timestamps must be strictly increasing and unique.")

    starts = df.drop_duplicates(subset="step", keep="first").copy()
    starts = starts.sort_values("time").reset_index(drop=True)
    start_t = starts["time"].to_numpy(dtype=float)
    target_t = start_t + DT

    valid = target_t <= times[-1]
    starts = starts.loc[valid].reset_index(drop=True)
    start_t = start_t[valid]
    target_t = target_t[valid]
    if len(starts) == 0:
        raise ValueError(f"{label}: no step-start samples have a full {DT:.3f} s future sample.")

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    yaw = np.unwrap(df["yaw"].to_numpy(dtype=float))

    x_future = np.interp(target_t, times, x)
    y_future = np.interp(target_t, times, y)
    yaw_future = np.interp(target_t, times, yaw)

    x_start = starts["x"].to_numpy(dtype=float)
    y_start = starts["y"].to_numpy(dtype=float)
    yaw_start = np.interp(start_t, times, yaw)

    X_minus = np.vstack((x_start, y_start, np.cos(yaw_start), np.sin(yaw_start)))
    X_plus = np.vstack((x_future, y_future, np.cos(yaw_future), np.sin(yaw_future)))
    U = np.vstack((
        starts["cmd_v"].to_numpy(dtype=float),
        starts["cmd_w"].to_numpy(dtype=float),
    ))

    dx = x_future - x_start
    dy = y_future - y_start
    forward = np.cos(yaw_start) * dx + np.sin(yaw_start) * dy
    sideways = -np.sin(yaw_start) * dx + np.cos(yaw_start) * dy
    turn = yaw_future - yaw_start
    movement = np.vstack((forward, sideways, turn))

    print(f"{label}: {len(df)} raw rows -> {len(starts)} valid step-start samples")
    return X_minus, U, X_plus, movement


def remove_duplicate_start_states(X_minus, U, X_plus, movement):
    """Keep the largest-movement sample for each identical X_minus column."""
    size = np.linalg.norm(movement, axis=0)
    order = np.argsort(-size, kind="stable")
    _, first = np.unique(X_minus[:, order], axis=1, return_index=True)
    keep = np.sort(order[first])

    return (
        X_minus[:, keep],
        U[:, keep],
        X_plus[:, keep],
        movement[:, keep],
        keep,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and deduplicate driving/braking reachability recordings."
    )
    parser.add_argument("--driving", required=True, type=Path)
    parser.add_argument("--braking", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    driving = load_recording(args.driving, "Driving")
    braking = load_recording(args.braking, "Braking")

    # Concatenate in the required order: driving first, braking second.
    X_minus = np.concatenate((driving[0], braking[0]), axis=1)
    U = np.concatenate((driving[1], braking[1]), axis=1)
    X_plus = np.concatenate((driving[2], braking[2]), axis=1)
    movement = np.concatenate((driving[3], braking[3]), axis=1)

    before = X_minus.shape[1]
    X_minus, U, X_plus, movement, keep = remove_duplicate_start_states(
        X_minus, U, X_plus, movement
    )

    driving_count = int(np.count_nonzero(keep < driving[0].shape[1]))
    braking_count = int(keep.size - driving_count)

    print("\nDuplicate-start-state removal:")
    print(f"  Before: {before}")
    print(f"  Removed: {before - X_minus.shape[1]}")
    print(f"  After: {X_minus.shape[1]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("X_0T_vipin.mat", {"X_0T": X_minus}),
        ("U_vipin.mat", {"U_full": U}),
        ("X_1T_vipin.mat", {"X_1T": X_plus}),
        ("movement_vipin.mat", {"movement": movement}),
    ]
    for filename, variables in outputs:
        output_path = args.output_dir / filename
        savemat(output_path, variables)
        print(f"Saved {output_path}")

    print("\nFinal dataset:")
    print(f"  Driving samples: {driving_count}")
    print(f"  Braking samples: {braking_count}")
    print(f"  Total samples:   {X_minus.shape[1]}")
    print(f"  X_0T:            {X_minus.shape}")
    print(f"  U_full:          {U.shape}")
    print(f"  X_1T:            {X_plus.shape}")
    print(f"  movement:        {movement.shape}")
    print(f"  Sampling period: {DT:.3f} s")


if __name__ == "__main__":
    main()

