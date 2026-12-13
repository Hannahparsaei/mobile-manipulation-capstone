# newTask result

- Controller: `ff_p`
- Proportional gain: `2.0`
- Integral gain: `0.0`
- Initial cube pose `(x, y, theta)`: `(0.85, 0.25, 0.25)`
- Goal cube pose `(x, y, theta)`: `(-0.25, -0.8, -1.0471975511965976)`
- Initial end-effector position offset: `0.6732 m`
- Initial end-effector orientation offset: `32.96 deg`
- Final error norm in the kinematic run: `0.084988`

Files:
- `youbot.csv`: 13-column Scene 6 animation input; no header.
- `Xerr.csv`: time and the six error-twist components.
- `Xerr.pdf`: error plot.
- `run.log`: run settings and command.

This is a kinematic simulation result. Please load the CSV into the official
CoppeliaSim Scene 6 and verify the grasp and placement before describing this
case as a successful pick-and-place result. Save the actual screen recording
as `coppeliasim.mp4` in this folder.
