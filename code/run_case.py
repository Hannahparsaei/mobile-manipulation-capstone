"""Run one youBot control experiment and save the assignment outputs."""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from controller import damped_pseudoinverse, feedback_control
from trajectory import cube_pose, generate_trajectory
from youbot import body_jacobian, end_effector_transform, next_state

DT = 0.01
REFERENCE_START = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
DEFAULT_INITIAL_CONFIG = np.array(
    [0.55, 0.22, 0.18, 0.0, 0.0, 0.2, -1.6, 0.0, 0.0, 0.0, 0.0, 0.0]
)


def transform_from_row(row):
    T = np.eye(4)
    T[:3, :3] = row[:9].reshape(3, 3)
    T[:3, 3] = row[9:12]
    return T


def run_case(
    output_dir,
    name,
    mode,
    kp,
    ki,
    cube_initial,
    cube_goal,
    initial_config=DEFAULT_INITIAL_CONFIG,
    max_speed=8.0,
    damping=0.05,
):
    """Simulate a controller and write CSV, error data, plot and run log."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q = np.asarray(initial_config, dtype=float).reshape(12).copy()
    initial_cube = cube_pose(*cube_initial)
    goal_cube = cube_pose(*cube_goal)
    reference = generate_trajectory(REFERENCE_START, initial_cube, goal_cube, DT)

    # The initial row is t=0. Every following row is one 10 ms integration step.
    robot_rows = [np.r_[q, 0.0]]
    error_rows = []
    integral_error = np.zeros(6)

    for index in range(len(reference) - 1):
        X = end_effector_transform(q)
        Xd = transform_from_row(reference[index])
        Xd_next = transform_from_row(reference[index + 1])

        commanded_twist, Xerr, integral_error = feedback_control(
            X,
            Xd,
            Xd_next,
            DT,
            kp=kp,
            ki=ki,
            integral=integral_error,
            mode=mode,
        )

        jacobian = body_jacobian(q)
        wheel_and_joint_speeds = damped_pseudoinverse(
            jacobian, damping=damping
        ) @ commanded_twist
        q = next_state(q, wheel_and_joint_speeds, DT, max_speed)
        robot_rows.append(np.r_[q, reference[index + 1, 12]])
        error_rows.append(np.r_[(index + 1) * DT, Xerr])

    robot_data = np.asarray(robot_rows)
    error_data = np.asarray(error_rows)

    # Scene 6 expects exactly 13 numeric columns and no header row.
    np.savetxt(output_dir / "youbot.csv", robot_data, delimiter=",", fmt="%.8f")
    np.savetxt(
        output_dir / "Xerr.csv",
        error_data,
        delimiter=",",
        header="time,wx,wy,wz,vx,vy,vz",
        comments="",
        fmt="%.8f",
    )

    labels = ["wx", "wy", "wz", "vx", "vy", "vz"]
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for component, label in enumerate(labels, start=1):
        axis.plot(error_data[:, 0], error_data[:, component], label=label)
    axis.axhline(0.0, linewidth=0.8)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("End-effector error")
    axis.set_title(f"{name}: six-component error")
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "Xerr.pdf")
    plt.close(fig)

    initial_actual = end_effector_transform(initial_config)
    position_offset = float(
        np.linalg.norm(initial_actual[:3, 3] - REFERENCE_START[:3, 3])
    )
    rotation_delta = initial_actual[:3, :3].T @ REFERENCE_START[:3, :3]
    cosine = np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0)
    orientation_offset_deg = float(np.degrees(np.arccos(cosine)))

    final_error_norm = float(np.linalg.norm(error_data[-1, 1:]))
    command = (
        f"python code/run_case.py --out results/{name} --name {name} "
        f"--mode {mode} --kp {kp} --ki {ki}"
    )
    log = [
        f"Case: {name}",
        f"Command: {command}",
        f"Controller: {mode}",
        f"Kp: {kp}",
        f"Ki: {ki}",
        f"Maximum wheel/joint speed: {max_speed} rad/s",
        f"Damping: {damping}",
        f"Initial cube pose (x, y, theta): {tuple(cube_initial)}",
        f"Goal cube pose (x, y, theta): {tuple(cube_goal)}",
        f"Initial robot configuration: {q_to_string(initial_config)}",
        f"Initial position error: {position_offset:.6f} m",
        f"Initial orientation error: {orientation_offset_deg:.6f} deg",
        f"Trajectory samples: {len(reference)}",
        f"CSV rows: {len(robot_data)}",
        f"CSV timestep: {DT:.2f} s",
        f"Final error norm: {final_error_norm:.6f}",
        "Generated kinematic simulation outputs.",
        "CoppeliaSim grasp and placement have not been verified by this script.",
    ]
    (output_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")

    case_readme = f"""# {name} result

- Controller: `{mode}`
- Proportional gain: `{kp}`
- Integral gain: `{ki}`
- Initial cube pose `(x, y, theta)`: `{tuple(cube_initial)}`
- Goal cube pose `(x, y, theta)`: `{tuple(cube_goal)}`
- Initial end-effector position offset: `{position_offset:.4f} m`
- Initial end-effector orientation offset: `{orientation_offset_deg:.2f} deg`
- Final error norm in the kinematic run: `{final_error_norm:.6f}`

Files:
- `youbot.csv`: 13-column Scene 6 animation input; no header.
- `Xerr.csv`: time and the six error-twist components.
- `Xerr.pdf`: error plot.
- `run.log`: run settings and command.

This is a kinematic simulation result. Please load the CSV into the official
CoppeliaSim Scene 6 and verify the grasp and placement before describing this
case as a successful pick-and-place result. Save the actual screen recording
as `coppeliasim.mp4` in this folder.
"""
    (output_dir / "README.md").write_text(case_readme, encoding="utf-8")

    return {
        "rows": len(robot_data),
        "final_error_norm": final_error_norm,
        "position_offset_m": position_offset,
        "orientation_offset_deg": orientation_offset_deg,
    }


def q_to_string(config):
    return "[" + ", ".join(f"{value:.6f}" for value in config) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/best")
    parser.add_argument("--name", default="best")
    parser.add_argument(
        "--mode", choices=["feedforward", "p", "pi", "ff_p", "ff_pi"],
        default="ff_p"
    )
    parser.add_argument("--kp", type=float, default=2.0)
    parser.add_argument("--ki", type=float, default=0.0)
    args = parser.parse_args()

    project_root = HERE.parent
    output = Path(args.out)
    if not output.is_absolute():
        output = project_root / output

    result = run_case(
        output,
        args.name,
        args.mode,
        args.kp,
        args.ki,
        (1.0, 0.0, 0.0),
        (0.0, -1.0, -np.pi / 2.0),
    )
    print(f"Wrote {result['rows']} CSV rows to {output}")
    print(f"Final error norm: {result['final_error_norm']:.6f}")


if __name__ == "__main__":
    main()
