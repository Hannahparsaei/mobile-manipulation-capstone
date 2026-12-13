# Test report

The project was checked against the numerical examples and file-format rules
published on the Northwestern Modern Robotics Mobile Manipulation Capstone
page.

## Automated checks

Run from the repository root:

```bash
python code/test_core.py
python code/run_all.py
python code/validate_results.py
```

The current test run passed:

- 100 random SE(3) exponential/logarithm round trips.
- An additional SE(3) round trip close to a 180-degree rotation.
- All three published wheel-odometry examples.
- Wheel and arm speed clipping.
- The published youBot forward-kinematics pose.
- The published 6-by-9 mobile-manipulator Jacobian (within the rounding of
the values printed on the course page).
- The published feedforward-control and end-effector-error example.
- Reference-trajectory dimensions, rotation matrices, gripper transitions,
and gripper wait lengths.

The generated result files were also checked:

| Case | `youbot.csv` | `Xerr.csv` | Duration |
|---|---:|---:|---:|
| best | 1843 x 13 | 1842 x 7 | 18.42 s |
| overshoot | 1843 x 13 | 1842 x 7 | 18.42 s |
| newTask | 1843 x 13 | 1842 x 7 | 18.42 s |

## Important boundary of these tests

These checks verify the mathematics, numerical reference examples, and CSV
structure. They do not replace playback in CoppeliaSim Scene 6. The grasp and
placement depend on the scene's contact physics and must be visually checked
in CoppeliaSim before the results are described as successful.
