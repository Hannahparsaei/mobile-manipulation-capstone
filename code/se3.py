"""SE(3) helpers used by the youBot kinematics and controller."""

import numpy as np


def skew(vector):
    """Convert a 3-vector into its skew-symmetric matrix."""
    x, y, z = np.asarray(vector, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def unskew(matrix):
    """Extract the vector represented by a 3-by-3 skew matrix."""
    matrix = np.asarray(matrix, dtype=float).reshape(3, 3)
    return np.array([matrix[2, 1], matrix[0, 2], matrix[1, 0]])


def so3_exp(omega):
    """Map an angular-velocity vector in so(3) to a rotation matrix."""
    omega = np.asarray(omega, dtype=float).reshape(3)
    theta = np.linalg.norm(omega)
    omega_hat = skew(omega)

    if theta < 1e-10:
        return np.eye(3) + omega_hat + 0.5 * omega_hat @ omega_hat

    return (
        np.eye(3)
        + np.sin(theta) / theta * omega_hat
        + (1.0 - np.cos(theta)) / theta**2 * (omega_hat @ omega_hat)
    )


def so3_log(rotation):
    """Map a rotation matrix to its axis-angle vector."""
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cosine)

    if theta < 1e-10:
        return unskew(0.5 * (rotation - rotation.T))

    # The usual formula divides by sin(theta), which is unstable near pi.
    if abs(theta - np.pi) < 1e-5:
        symmetric_part = 0.5 * (rotation + rotation.T)
        _, eigenvectors = np.linalg.eigh(symmetric_part)
        axis = eigenvectors[:, -1]
        axis /= max(np.linalg.norm(axis), 1e-12)

        # Just below pi, the skew part still tells us the correct sign. At
        # exactly pi the sign is ambiguous, so choose a repeatable convention.
        skew_vector = unskew(rotation - rotation.T)
        if np.linalg.norm(skew_vector) > 1e-8:
            if np.dot(axis, skew_vector) < 0.0:
                axis = -axis
        else:
            largest_component = int(np.argmax(np.abs(axis)))
            if axis[largest_component] < 0.0:
                axis = -axis
        return theta * axis

    return theta / (2.0 * np.sin(theta)) * unskew(rotation - rotation.T)


def se3_exp(twist):
    """Map a 6-vector [omega, v] to an SE(3) transformation."""
    twist = np.asarray(twist, dtype=float).reshape(6)
    omega, velocity = twist[:3], twist[3:]
    theta = np.linalg.norm(omega)
    omega_hat = skew(omega)
    rotation = so3_exp(omega)

    if theta < 1e-10:
        G = np.eye(3) + 0.5 * omega_hat + (omega_hat @ omega_hat) / 6.0
    else:
        G = (
            np.eye(3)
            + (1.0 - np.cos(theta)) / theta**2 * omega_hat
            + (theta - np.sin(theta)) / theta**3 * (omega_hat @ omega_hat)
        )

    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = G @ velocity
    return transform


def se3_log(transform):
    """Map an SE(3) transformation to its 6-vector logarithm [omega, v]."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    omega = so3_log(transform[:3, :3])
    theta = np.linalg.norm(omega)
    omega_hat = skew(omega)

    if theta < 1e-10:
        G_inverse = (
            np.eye(3) - 0.5 * omega_hat + (omega_hat @ omega_hat) / 12.0
        )
    else:
        half_theta = theta / 2.0
        coefficient = (1.0 / theta**2) * (
            1.0 - half_theta / np.tan(half_theta)
        )
        G_inverse = (
            np.eye(3) - 0.5 * omega_hat + coefficient * (omega_hat @ omega_hat)
        )

    return np.r_[omega, G_inverse @ transform[:3, 3]]


def inverse_transform(transform):
    """Invert a rigid transformation without a general matrix inverse."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    rotation = transform[:3, :3]
    position = transform[:3, 3]

    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ position
    return inverse


# Keep the short name used throughout the project files.
invT = inverse_transform


def adjoint(transform):
    """Return the 6-by-6 adjoint matrix for an SE(3) transformation."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    rotation = transform[:3, :3]
    position = transform[:3, 3]

    result = np.zeros((6, 6))
    result[:3, :3] = rotation
    result[3:, 3:] = rotation
    result[3:, :3] = skew(position) @ rotation
    return result


def matrix_exp6_from_screw(screw_axis, angle):
    """Exponentiate a screw axis multiplied by its joint displacement."""
    return se3_exp(np.asarray(screw_axis, dtype=float).reshape(6) * float(angle))


def fkin_body(home_transform, body_screws, joint_angles):
    """Forward kinematics using the product-of-exponentials body form."""
    transform = np.asarray(home_transform, dtype=float).reshape(4, 4).copy()
    body_screws = np.asarray(body_screws, dtype=float)
    joint_angles = np.asarray(joint_angles, dtype=float).reshape(-1)

    if body_screws.shape != (6, len(joint_angles)):
        raise ValueError("body_screws must have one column per joint angle")

    for index in range(len(joint_angles)):
        transform = transform @ matrix_exp6_from_screw(
            body_screws[:, index], joint_angles[index]
        )
    return transform


def jacobian_body(body_screws, joint_angles):
    """Calculate the manipulator body Jacobian from its screw axes."""
    body_screws = np.asarray(body_screws, dtype=float)
    joint_angles = np.asarray(joint_angles, dtype=float).reshape(-1)

    if body_screws.shape != (6, len(joint_angles)):
        raise ValueError("body_screws must have one column per joint angle")

    jacobian = body_screws.copy()
    transform = np.eye(4)
    for index in range(len(joint_angles) - 2, -1, -1):
        transform = transform @ matrix_exp6_from_screw(
            -body_screws[:, index + 1], joint_angles[index + 1]
        )
        jacobian[:, index] = adjoint(transform) @ body_screws[:, index]
    return jacobian


def interpolate_se3(start, end, fraction):
    """Interpolate between two poses along a constant screw path."""
    start = np.asarray(start, dtype=float).reshape(4, 4)
    end = np.asarray(end, dtype=float).reshape(4, 4)
    relative_motion = se3_log(invT(start) @ end)
    return start @ se3_exp(relative_motion * float(fraction))


def pose_row(transform, gripper_state):
    """Pack a pose and gripper command into the trajectory's 13-value row."""
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    return np.r_[transform[:3, :3].reshape(9), transform[:3, 3], float(gripper_state)]
