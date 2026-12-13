"""Kinematics and odometry for the five-joint youBot mobile manipulator."""

import numpy as np

from se3 import adjoint, fkin_body, jacobian_body, invT

WHEEL_RADIUS = 0.0475
HALF_LENGTH = 0.235  # half the front-to-back wheel spacing
HALF_WIDTH = 0.150   # half the left-to-right wheel spacing

T_B0 = np.eye(4)
T_B0[:3, 3] = [0.1662, 0.0, 0.0026]

M_0E = np.eye(4)
M_0E[:3, 3] = [0.033, 0.0, 0.6546]

# Body screw axes, expressed in the end-effector home frame.
B_LIST = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, -1.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, -0.5076, -0.3526, -0.2176, 0.0],
        [0.033, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    dtype=float,
)


def chassis_transform(phi, x, y):
    """Pose of the chassis frame relative to the floor frame."""
    c, s = np.cos(phi), np.sin(phi)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [x, y, 0.0963]
    return T


def end_effector_transform(config):
    """Compute T_se from [phi, x, y, five arm joints, four wheel angles]."""
    q = np.asarray(config, dtype=float).reshape(12)
    T_sb = chassis_transform(*q[:3])
    T_0e = fkin_body(M_0E, B_LIST, q[3:8])
    return T_sb @ T_B0 @ T_0e


def body_jacobian(config):
    """Return the 6-by-9 mobile-manipulator Jacobian in frame {e}."""
    q = np.asarray(config, dtype=float).reshape(12)
    T_0e = fkin_body(M_0E, B_LIST, q[3:8])

    # Wheel rates map to the chassis body twist [wz, vx, vy].
    wheel_map = (WHEEL_RADIUS / 4.0) * np.array(
        [
            [
                -1.0 / (HALF_LENGTH + HALF_WIDTH),
                1.0 / (HALF_LENGTH + HALF_WIDTH),
                1.0 / (HALF_LENGTH + HALF_WIDTH),
                -1.0 / (HALF_LENGTH + HALF_WIDTH),
            ],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0, 1.0],
        ]
    )
    chassis_jacobian = np.zeros((6, 4))
    chassis_jacobian[2, :] = wheel_map[0, :]
    chassis_jacobian[3, :] = wheel_map[1, :]
    chassis_jacobian[4, :] = wheel_map[2, :]

    T_eb = invT(T_B0 @ T_0e)
    base_part = adjoint(T_eb) @ chassis_jacobian
    arm_part = jacobian_body(B_LIST, q[3:8])
    return np.hstack((base_part, arm_part))


def next_state(config, controls, dt=0.01, max_speed=12.0):
    """Integrate one time step using the odometry model from Modern Robotics.

    Args:
        config: 12 values [phi, x, y, arm joints, wheel angles].
        controls: 9 values [four wheel speeds, five arm-joint speeds].
        dt: integration period in seconds.
        max_speed: symmetric angular-speed limit in rad/s.

    Returns:
        Updated 12-value robot configuration.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if max_speed <= 0:
        raise ValueError("max_speed must be positive")

    q = np.asarray(config, dtype=float).reshape(12).copy()
    u = np.asarray(controls, dtype=float).reshape(9)
    u = np.clip(u, -max_speed, max_speed)

    wheel_speeds = u[:4]
    joint_speeds = u[4:]

    # Wheel rates produce the chassis body twist [dphi, dx_body, dy_body].
    dphi = (
        WHEEL_RADIUS
        / (4.0 * (HALF_LENGTH + HALF_WIDTH))
        * (-wheel_speeds[0] + wheel_speeds[1]
           + wheel_speeds[2] - wheel_speeds[3])
        * dt
    )
    dx_body = WHEEL_RADIUS / 4.0 * np.sum(wheel_speeds) * dt
    dy_body = (
        WHEEL_RADIUS / 4.0
        * (-wheel_speeds[0] + wheel_speeds[1]
           - wheel_speeds[2] + wheel_speeds[3])
        * dt
    )

    # Integrate the chassis twist with the SE(2) odometry expression.
    if abs(dphi) < 1e-9:
        delta_body = np.array([dx_body, dy_body])
    else:
        delta_body = np.array(
            [
                np.sin(dphi) / dphi * dx_body
                - (1.0 - np.cos(dphi)) / dphi * dy_body,
                (1.0 - np.cos(dphi)) / dphi * dx_body
                + np.sin(dphi) / dphi * dy_body,
            ]
        )

    phi = q[0]
    c, s = np.cos(phi), np.sin(phi)
    q[0] += dphi
    q[1:3] += np.array([[c, -s], [s, c]]) @ delta_body
    q[3:8] += joint_speeds * dt
    q[8:12] += wheel_speeds * dt
    return q
