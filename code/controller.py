"""Task-space control laws and a damped least-squares Jacobian inverse."""

import numpy as np

from se3 import adjoint, invT, se3_log


def feedback_control(
    X,
    Xd,
    Xd_next,
    dt,
    kp=0.0,
    ki=0.0,
    integral=None,
    mode="ff_pi",
):
    """Calculate the commanded end-effector body twist.

    Supported modes: ``feedforward``, ``p``, ``pi``, ``ff_p`` and ``ff_pi``.
    ``kp`` and ``ki`` may be scalars or 6-by-6 gain matrices.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")

    if integral is None:
        integral = np.zeros(6)
    integral = np.asarray(integral, dtype=float).reshape(6)

    Xerr = se3_log(invT(X) @ Xd)
    Vd = se3_log(invT(Xd) @ Xd_next) / dt
    Vff = adjoint(invT(X) @ Xd) @ Vd
    integral_next = integral + Xerr * dt

    kp_term = np.asarray(kp) @ Xerr if np.ndim(kp) == 2 else float(kp) * Xerr
    ki_term = (
        np.asarray(ki) @ integral_next
        if np.ndim(ki) == 2
        else float(ki) * integral_next
    )

    if mode == "feedforward":
        V = Vff
    elif mode == "p":
        V = kp_term
    elif mode == "pi":
        V = kp_term + ki_term
    elif mode == "ff_p":
        V = Vff + kp_term
    elif mode == "ff_pi":
        V = Vff + kp_term + ki_term
    else:
        raise ValueError(f"Unknown control mode: {mode}")

    return V, Xerr, integral_next


def damped_pseudoinverse(J, damping=0.03):
    """Return a damped least-squares inverse of a 6-by-n Jacobian."""
    J = np.asarray(J, dtype=float)
    if J.ndim != 2 or J.shape[0] != 6:
        raise ValueError("J must be a 6-by-n matrix")
    if damping < 0:
        raise ValueError("damping cannot be negative")
    regularized = J @ J.T + damping**2 * np.eye(6)
    return J.T @ np.linalg.solve(regularized, np.eye(6))
