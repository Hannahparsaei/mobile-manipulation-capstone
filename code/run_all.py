"""Generate the three result folders used in the capstone submission."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_case import DEFAULT_INITIAL_CONFIG, run_case

PROJECT_ROOT = HERE.parent
DEFAULT_CUBE_START = (1.0, 0.0, 0.0)
DEFAULT_CUBE_GOAL = (0.0, -1.0, -np.pi / 2.0)

experiments = [
    # These are initial gain choices for comparison, not pre-validated optima.
    ("best", "ff_p", 2.0, 0.0, DEFAULT_CUBE_START, DEFAULT_CUBE_GOAL),
    ("overshoot", "ff_pi", 5.0, 0.8, DEFAULT_CUBE_START, DEFAULT_CUBE_GOAL),
    (
        "newTask",
        "ff_p",
        2.0,
        0.0,
        (0.85, 0.25, 0.25),
        (-0.25, -0.80, -np.pi / 3.0),
    ),
]

for name, mode, kp, ki, cube_start, cube_goal in experiments:
    print(f"\nRunning {name}...")
    result = run_case(
        PROJECT_ROOT / "results" / name,
        name,
        mode,
        kp,
        ki,
        cube_start,
        cube_goal,
        initial_config=DEFAULT_INITIAL_CONFIG,
    )
    print(f"  CSV rows: {result['rows']}")
    print(f"  Final error norm: {result['final_error_norm']:.6f}")

print("\nAll three kinematic result sets have been generated.")
print("Next, validate each CSV in CoppeliaSim Scene 6 and record the videos.")
