"""Numerical regression tests based on the capstone specification."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from controller import feedback_control
from se3 import invT, se3_exp, se3_log, so3_log
from trajectory import cube_pose, generate_trajectory
from run_case import DEFAULT_INITIAL_CONFIG, REFERENCE_START
from youbot import body_jacobian, end_effector_transform, next_state


def check(name, condition, tolerance=None):
    status = "PASS" if condition else "FAIL"
    suffix = f" (tolerance: {tolerance})" if tolerance else ""
    print(f"{status}: {name}{suffix}")
    if not condition:
        raise AssertionError(name)


def test_se3_round_trip():
    rng = np.random.default_rng(7)
    all_round_trips_passed = True
    for _ in range(100):
        twist = rng.normal(size=6) * 0.4
        recovered = se3_log(se3_exp(twist))
        all_round_trips_passed &= np.allclose(recovered, twist, atol=1e-8)
    check("100 random SE(3) exp/log round trips", all_round_trips_passed)

    # The logarithm needs a separate numerical check close to a 180-degree turn.
    near_pi_axis = np.array([0.3, -0.7, 0.4])
    near_pi_axis /= np.linalg.norm(near_pi_axis)
    near_pi_twist = np.r_[near_pi_axis * (np.pi - 1e-7), [0.1, 0.2, 0.3]]
    near_pi_recovered = se3_log(se3_exp(near_pi_twist))
    check("SE(3) exp/log round trip near 180 degrees",
          np.allclose(near_pi_recovered, near_pi_twist, atol=1e-6))

    check("SE(3) inverse", np.allclose(se3_exp([0, 0, 0, 1, 2, 3]) @
                                         invT(se3_exp([0, 0, 0, 1, 2, 3])),
                                         np.eye(4), atol=1e-10))


def test_odometry_reference_cases():
    expected = [
        ((10, 10, 10, 10), np.array([0.0, 0.475, 0.0])),
        ((-10, 10, -10, 10), np.array([0.0, 0.0, 0.475])),
        ((-10, 10, 10, -10), np.array([1.2337662338, 0.0, 0.0])),
    ]
    for wheel_rates, target in expected:
        q = np.zeros(12)
        controls = np.r_[wheel_rates, np.zeros(5)]
        for _ in range(100):
            q = next_state(q, controls, dt=0.01, max_speed=100.0)
        check(f"odometry sample {wheel_rates}", np.allclose(q[:3], target, atol=1e-8))

    q = next_state(np.zeros(12), np.r_[np.ones(4)*10, np.ones(5)*10], 1.0, 5.0)
    check("speed limit clips wheel and arm speeds", np.allclose(q[3:8], 5.0) and
          np.allclose(q[8:12], 5.0))


def test_kinematics_and_jacobian():
    q = np.zeros(12)
    q[5], q[6] = 0.2, -1.6
    X = end_effector_transform(q)
    expected_X = np.array(
        [[0.170, 0.0, 0.985, 0.387], [0.0, 1.0, 0.0, 0.0],
         [-0.985, 0.0, 0.170, 0.570], [0.0, 0.0, 0.0, 1.0]]
    )
    check("forward kinematics matches the published test pose",
          np.allclose(X, expected_X, atol=1.5e-3))

    expected_J = np.array(
        [
            [0.030, -0.030, -0.030, 0.030, -0.985, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, -1, -1, 0],
            [-0.005, 0.005, 0.005, -0.005, 0.170, 0, 0, 0, 1],
            [0.002, 0.002, 0.002, 0.002, 0, -0.240, -0.214, -0.218, 0],
            [-0.024, 0.024, 0, 0, 0.221, 0, 0, 0, 0],
            [0.012, 0.012, 0.012, 0.012, 0, -0.288, -0.135, 0, 0],
        ], dtype=float,
    )
    check("mobile-manipulator Jacobian matches the published matrix",
          np.allclose(body_jacobian(q), expected_J, atol=1.5e-3))


def test_feedback_control_example():
    X = np.array(
        [[0.170, 0, 0.985, 0.387], [0, 1, 0, 0],
         [-0.985, 0, 0.170, 0.570], [0, 0, 0, 1]], dtype=float
    )
    Xd = np.array(
        [[0, 0, 1, 0.5], [0, 1, 0, 0], [-1, 0, 0, 0.5], [0, 0, 0, 1]],
        dtype=float,
    )
    Xd_next = np.array(
        [[0, 0, 1, 0.6], [0, 1, 0, 0], [-1, 0, 0, 0.3], [0, 0, 0, 1]],
        dtype=float,
    )
    V, error, integral = feedback_control(
        X, Xd, Xd_next, 0.01, kp=0.0, ki=0.0,
        integral=np.zeros(6), mode="ff_pi"
    )
    check("feedforward twist matches published example",
          np.allclose(V, [0, 0, 0, 21.409, 0, 6.455], atol=0.02))
    check("error twist matches published example",
          np.allclose(error, [0, 0.171, 0, 0.080, 0, 0.107], atol=0.002))
    check("integral update uses error times dt",
          np.allclose(integral, error * 0.01))


def test_trajectory_and_csv_contract():
    actual_start = end_effector_transform(DEFAULT_INITIAL_CONFIG)
    position_offset = np.linalg.norm(actual_start[:3, 3] - REFERENCE_START[:3, 3])
    relative_rotation = actual_start[:3, :3].T @ REFERENCE_START[:3, :3]
    orientation_offset = np.arccos(
        np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0)
    )
    check("initial end-effector position offset is at least 0.2 m", position_offset >= 0.2)
    check("initial end-effector orientation offset is at least 30 degrees",
          np.degrees(orientation_offset) >= 30.0)

    T_start = np.array(
        [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0.5], [0, 0, 0, 1]],
        dtype=float,
    )
    trajectory = generate_trajectory(
        T_start, cube_pose(1, 0, 0), cube_pose(0, -1, -np.pi/2)
    )
    check("trajectory has 13 columns", trajectory.ndim == 2 and trajectory.shape[1] == 13)
    check("trajectory rotations are orthonormal",
          all(np.allclose(row[:9].reshape(3, 3).T @ row[:9].reshape(3, 3),
                          np.eye(3), atol=1e-8) for row in trajectory[::100]))
    gripper = trajectory[:, 12]
    transitions = np.where(np.diff(gripper) != 0)[0]
    check("trajectory contains exactly close and open transitions", len(transitions) == 2)
    for transition in transitions:
        state = gripper[transition + 1]
        count = 0
        for value in gripper[transition + 1:]:
            if value != state:
                break
            count += 1
        check("gripper wait contains at least 63 rows", count >= 63)


def main():
    test_se3_round_trip()
    test_odometry_reference_cases()
    test_kinematics_and_jacobian()
    test_feedback_control_example()
    test_trajectory_and_csv_contract()
    print("\nAll regression tests passed.")


if __name__ == "__main__":
    main()
