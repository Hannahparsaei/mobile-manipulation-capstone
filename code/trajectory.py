"""Build the eight reference segments for the youBot pick-and-place task."""

import numpy as np

from se3 import interpolate_se3, pose_row

DEFAULT_DT = 0.01


def cube_pose(x, y, theta, z=0.025):
    """Return the cube frame in the world frame (position in metres)."""
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def make_transform(rotation, position):
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=float)
    T[:3, 3] = np.asarray(position, dtype=float)
    return T


def quintic_time_scaling(u):
    """Smooth time scaling with zero velocity and acceleration at both ends."""
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def move_segment(T_start, T_end, duration, gripper_state, dt=DEFAULT_DT):
    """Generate a rest-to-rest screw path at the requested sample period."""
    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    steps = int(round(duration / dt))
    if steps < 1:
        raise ValueError("A segment must contain at least one time step")

    rows = []
    for i in range(steps + 1):
        u = i / steps
        s = quintic_time_scaling(u)
        T = interpolate_se3(T_start, T_end, s)
        rows.append(pose_row(T, gripper_state))
    return np.asarray(rows)


def wait_segment(T, duration, gripper_state, dt=DEFAULT_DT):
    """Hold the end-effector still while the gripper changes state."""
    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    steps = int(round(duration / dt))
    # The assignment asks for at least 63 identical samples during actuation.
    sample_count = max(63, steps + 1)
    row = pose_row(T, gripper_state)
    return np.repeat(row[np.newaxis, :], sample_count, axis=0)


def generate_trajectory(
    T_start,
    cube_initial,
    cube_goal,
    dt=DEFAULT_DT,
    grasp_height=0.02,
    standoff_height=0.15,
):
    """Return an N-by-13 reference trajectory for the eight task phases.

    Each row contains the first three rows of T_se (12 values), followed by
    the gripper command (0=open, 1=closed).
    """
    if standoff_height <= grasp_height:
        raise ValueError("standoff_height must be greater than grasp_height")

    # The end-effector x-axis points down when the fingers are above the cube.
    grasp_rotation = np.array(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    T_ce_grasp = make_transform(grasp_rotation, [0.0, 0.0, grasp_height])
    T_ce_standoff = make_transform(
        grasp_rotation, [0.0, 0.0, standoff_height]
    )

    T_pick = cube_initial @ T_ce_grasp
    T_pick_standoff = cube_initial @ T_ce_standoff
    T_place = cube_goal @ T_ce_grasp
    T_place_standoff = cube_goal @ T_ce_standoff

    # Keep every sample in the gripper waits. Those repeated rows are not
    # redundant: CoppeliaSim needs the full 0.625 s to finish the action.
    segments = [
        move_segment(T_start, T_pick_standoff, 5.0, 0, dt),
        move_segment(T_pick_standoff, T_pick, 1.5, 0, dt),
        wait_segment(T_pick, 0.70, 1, dt),
        move_segment(T_pick, T_pick_standoff, 1.5, 1, dt),
        move_segment(T_pick_standoff, T_place_standoff, 6.0, 1, dt),
        move_segment(T_place_standoff, T_place, 1.5, 1, dt),
        wait_segment(T_place, 0.70, 0, dt),
        move_segment(T_place, T_place_standoff, 1.5, 0, dt),
    ]

    # Drop only the shared endpoint of normal motion segments. Keep the first
    # row of each wait segment because that row triggers the gripper transition.
    trajectory = [segments[0]]
    for index, segment in enumerate(segments[1:], start=1):
        if index in (2, 6):  # close/open: preserve every wait sample
            trajectory.append(segment)
        else:
            trajectory.append(segment[1:])

    return np.vstack(trajectory)
