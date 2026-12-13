# Mobile Manipulation Capstone

A Python implementation of the Mobile Manipulation Capstone from the
[Modern Robotics course](https://hades.mech.northwestern.edu/index.php/Mobile_Manipulation_Capstone).
The project models the KUKA youBot mobile manipulator, generates a pick-and-place
reference path, and uses task-space control to track that path.

This repository is intended to be readable and easy to experiment with. Each
main part of the project is kept in a separate Python module, and the test
script checks the numerical examples published on the course page.

## What is included

- **SE(3) utilities** — exponential and logarithm maps, adjoint transforms,
  forward kinematics, and body Jacobians.
- **youBot model** — chassis transform, five-joint arm kinematics, mobile
  manipulator Jacobian, and mecanum-wheel odometry.
- **Trajectory generation** — the eight phases of the pick-and-place task,
  with quintic time scaling for rest-to-rest motion.
- **Task-space controller** — feedforward, P, PI, feedforward-plus-P, and
  feedforward-plus-PI control options.
- **Experiment scripts** — generate the three result folders and save the
  animation CSV, error data, error plot, and run settings.

## Project layout

```text
mobile-manipulation-capstone/
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── controller.py
│   ├── run_all.py
│   ├── run_case.py
│   ├── se3.py
│   ├── test_core.py
│   ├── trajectory.py
│   └── youbot.py
└── results/
    ├── best/
    ├── overshoot/
    └── newTask/
```

## Requirements

- Python 3.10 or later
- NumPy
- Matplotlib

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Run the tests

From the repository root:

```bash
python code/test_core.py
```

The tests cover:

1. SE(3) exponential/logarithm round trips.
2. The three wheel-odometry examples listed in the capstone instructions.
3. The published youBot forward-kinematics pose and mobile-manipulator Jacobian.
4. The published feedforward-control example.
5. The 13-column reference trajectory format and the gripper wait periods.

## Generate the result folders

```bash
python code/run_all.py
```

This runs the initial `best`, `overshoot`, and `newTask` parameter sets and
writes the following files into each result folder:

- `youbot.csv` — 13 numeric columns per row, with no header, ready to be tested
  in CoppeliaSim Scene 6.
- `Xerr.csv` — time and the six components of the end-effector error twist.
- `Xerr.pdf` — a plot of the six error components over time.
- `run.log` — the inputs and settings used for that run.
- `README.md` — a short description of the individual experiment.

To run one experiment with different gains, for example:

```bash
python code/run_case.py --out results/best --name best --mode ff_p --kp 2.0 --ki 0.0
```

Available controller modes are `feedforward`, `p`, `pi`, `ff_p`, and `ff_pi`.
The current gain values are starting points for experiments; they should be
adjusted after reviewing the error plots and the CoppeliaSim animation.

## Model and implementation notes

The youBot dimensions and screw axes are taken from the kinematics section of
the course project. The chassis uses the published frame height, arm-base
offset, wheel radius, and wheel spacing. The mobile manipulator Jacobian is
formed by combining the wheel contribution with the arm body Jacobian.

A damped least-squares inverse is used instead of an undamped pseudoinverse.
This is a numerical choice intended to reduce very large commands near poorly
conditioned configurations. Wheel and arm speeds are also clipped to the
configured maximum speed.

The trajectory contains the eight phases described in the assignment:

1. Move to a standoff pose above the initial cube location.
2. Lower the gripper to the grasp pose.
3. Close the gripper and wait.
4. Lift the cube to the standoff pose.
5. Move to the destination standoff pose.
6. Lower the cube.
7. Open the gripper and wait.
8. Retreat to the destination standoff pose.

The gripper wait segments deliberately retain at least 63 repeated rows. This
is important because Scene 6 needs up to 0.625 seconds to complete a gripper
opening or closing action.

## Validation status and limitations

The numerical regression tests pass, including the reference odometry,
forward-kinematics, Jacobian, and controller examples published on the course
page. The generated animation files are also checked for 13 numeric columns
and a 0.01-second sample interval.

**The CSV files have not yet been validated in CoppeliaSim Scene 6.** A
kinematic run alone cannot confirm that the fingers physically grasp the cube
or that the cube remains in the gripper during transport. Before treating any
case as a successful pick-and-place result, load its CSV into the official
Scene 6, inspect the motion, tune the gains if needed, and record the actual
simulation as `coppeliasim.mp4` in the matching result folder.

The `best` and `overshoot` folder names currently identify the intended
experiments; they are not a claim that the gain settings have already been
confirmed as the best response or as a repeatable overshoot response in
CoppeliaSim.

## Reference

Northwestern University, *Modern Robotics — Mobile Manipulation Capstone*:
https://hades.mech.northwestern.edu/index.php/Mobile_Manipulation_Capstone
