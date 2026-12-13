"""Check that generated result files follow the Scene 6 CSV requirements."""

from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES = ("best", "overshoot", "newTask")


def validate_case(case_name):
    folder = PROJECT_ROOT / "results" / case_name
    csv_path = folder / "youbot.csv"
    error_path = folder / "Xerr.csv"

    if not csv_path.is_file() or not error_path.is_file():
        raise FileNotFoundError(f"Missing generated data for {case_name}")

    robot = np.loadtxt(csv_path, delimiter=",")
    error = np.loadtxt(error_path, delimiter=",", skiprows=1)

    if robot.ndim != 2 or robot.shape[1] != 13:
        raise ValueError(f"{case_name}: youbot.csv must have 13 columns")
    if not np.isfinite(robot).all():
        raise ValueError(f"{case_name}: youbot.csv contains non-finite values")
    if error.ndim != 2 or error.shape[1] != 7:
        raise ValueError(f"{case_name}: Xerr.csv must have 7 columns")
    if len(robot) != len(error) + 1:
        raise ValueError(f"{case_name}: robot and error logs have inconsistent lengths")
    if not set(np.unique(robot[:, 12])).issubset({0.0, 1.0}):
        raise ValueError(f"{case_name}: gripper column must contain only 0 or 1")

    transitions = np.flatnonzero(np.diff(robot[:, 12]) != 0.0)
    if len(transitions) != 2:
        raise ValueError(f"{case_name}: expected one close and one open transition")

    for transition in transitions:
        new_state = robot[transition + 1, 12]
        hold_rows = 0
        for state in robot[transition + 1:, 12]:
            if state != new_state:
                break
            hold_rows += 1
        if hold_rows < 63:
            raise ValueError(f"{case_name}: gripper wait has fewer than 63 rows")

    duration = (len(robot) - 1) * 0.01
    return robot.shape, error.shape, duration


def main():
    for case in CASES:
        robot_shape, error_shape, duration = validate_case(case)
        print(
            f"PASS: {case}: youbot.csv {robot_shape}, Xerr.csv {error_shape}, "
            f"duration {duration:.2f} s"
        )
    print("All generated result files pass the format checks.")


if __name__ == "__main__":
    main()
