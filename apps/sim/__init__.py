"""
sim -- a virtual Go2 that speaks the same protocol as the real one.

## Where this sits

The project already splits into three processes, and the only one that touches
hardware is the driver (port 8800): everything above it speaks HTTP. So the
simulator replaces the *controller* underneath the driver, not the driver itself.

    web/  ──►  apps/agent/  ──►  apps/driver/robot_driver.py  ──►  go2_agent/go2_core
                                             │                        ↑
                                             └──── --sim ──►  sim/SimGo2Controller

That choice is deliberate. A second driver process would drift: the action registry,
the parameter clamping and the turn-clearance guard would slowly stop matching the
real one, and the day a generated behaviour passed in the simulator and was refused
on hardware would be a very confusing day. With `--sim` the *entire* stack above the
controller is the same code, so anything the simulator allows, the robot allows.

## Why not a physics engine

A rigid-body simulator would be more faithful and much more work to build, tune and
keep deterministic. What is actually needed here is: correct geometry, a lidar that
sees it, collision, and a motion model that reproduces the robot's *measured*
imperfections. That is a 2.5D world -- vertical prisms on a floor plane -- which
raycasts exactly and runs in milliseconds.

## The 2.5D trick

Walls and furniture are vertical prisms: a 2D footprint plus a `z` range. So a lidar
ray can be resolved in two cheap steps per azimuth:

  1. cast one horizontal ray, getting every footprint it crosses, sorted by distance;
  2. for each elevation step, walk those hits and take the first one whose vertical
     span contains the ray's height at that distance.

`360 * N` segment tests per frame instead of `360 * elevations * N`, and it is exact
for prisms rather than an approximation.

## Realism that is worth the effort and realism that is not

Worth it: the accumulated voxel map with drift (a biased odometry makes the map
smear, exactly as on hardware), thin parts being lost by voxel quantisation, dropped
commands being silently dropped, and a systematic turn radius when going straight.

Not worth it: contact dynamics, foot placement, motor torque. They cost weeks and
change none of the agent decisions this exists to test.
"""
