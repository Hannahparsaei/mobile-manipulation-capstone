# overshoot result

- Controller: `ff_pi`
- Proportional gain: `5.0`
- Integral gain: `0.8`
- Initial cube pose `(x, y, theta)`: `(1.0, 0.0, 0.0)`
- Goal cube pose `(x, y, theta)`: `(0.0, -1.0, -1.5707963267948966)`
- Initial end-effector position offset: `0.6732 m`
- Initial end-effector orientation offset: `32.96 deg`
- Final error norm in the kinematic run: `0.069280`

Files:
- `youbot.csv`: 13-column Scene 6 animation input; no header.
- `Xerr.csv`: time and the six error-twist components.
- `Xerr.pdf`: error plot.
- `run.log`: run settings and command.

This is a kinematic simulation result. Please load the CSV into the official
CoppeliaSim Scene 6 and verify the grasp and placement before describing this
case as a successful pick-and-place result. Save the actual screen recording
as `coppeliasim.mp4` in this folder.
