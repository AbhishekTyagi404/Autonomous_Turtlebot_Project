# ME 597 Final Project: Autonomous Mapping, Navigation and Search (TurtleBot3, Gazebo)

Abhishek Tyagi, ME 597 Autonomous Systems (Fall 2026).
ROS 2 Humble, Gazebo, TurtleBot3 Waffle.

This repository holds the files submitted for the final project, laid out as the
course README asks, plus the full bug log of the work.

```
turtlebot3_gazebo/
    maps/
        map.pgm            map saved from Task 1 (house world)
        map.yaml
    src/lab4/
        task1.py           Task 1: autonomous mapping
        task2.py           Task 2: navigation with moving trash cans
        task2_bonus.py     Task 2 bonus: RRT* local replanner
        task3.py           Task 3: search and localize the red, green, blue balls
PROJECT_INSTRUCTIONS.md    course task rules, grading, deliverables + Piazza notes
STATUS.md                  where each task stands, open problems, what to fix next
BUG_LOG.txt                every bug, change, test and Gazebo result, with dates
MD5SUMS.txt                checksums of the files in this snapshot
```

Copy `maps/` and `src/lab4/` into `turtlebot3_gazebo` of the course workspace, then
`colcon build --packages-select turtlebot3_gazebo`. All paths in the code are
relative (`get_package_share_directory`).

## How to run

| Task | Command |
|---|---|
| Task 1 | `ros2 launch turtlebot3_gazebo mapper.launch.py` |
| Task 2 | `ros2 launch turtlebot3_gazebo navigator.launch.py static_obstacles:=true`, then `pkill -f lib/turtlebot3_gazebo/static_obstacles` (see the note below), then in another terminal `python3 dynamic_obstacles.py` (course script, Piazza @55). Goals from RViz "2D Goal Pose" or `/move_base_simple/goal`. |
| Task 2 bonus | `ros2 launch turtlebot3_gazebo navigator.launch.py static_obstacles:=true bonus:=true` |
| Task 3 | `ros2 launch turtlebot3_gazebo navigator.launch.py spawn_objects:=true` (static obstacles, as graded) |

Course answer on Piazza (Dec 3): Task 2 is graded with moving obstacles only and Task 3
with static obstacles.

Note on moving can tests: `static_obstacles.py` (and `static_obstacles_task3.py`) put the
cans back at fixed spots every 0.1 s for as long as they run. `dynamic_obstacles.py` moves
the same models (`obstacle0`, `obstacle1`), so with both running a can jumps between its
lane and the fixed spot. The static script is stopped before the moving cans start.

Saving the Task 1 map:
`ros2 run nav2_map_server map_saver_cli -f map --ros-args -p map_subscribe_transient_local:=true`

## Approach

### Task 1: autonomous mapping (`task1.py`)
* Frontier exploration on the live SLAM map. Frontier pieces close to each other are
  joined, and every reachable cell next to a frontier is scored by path length minus
  the unknown space around it.
* A* over free and unknown cells (unknown costs 3x), replanned on every map update,
  with a LiDAR safety stop.
* The next goal is picked while still driving. Scrap frontiers far away are skipped,
  and the current goal keeps a small bonus so the robot does not switch back and forth.
* Frontier goal cells are grown only through cells that are not wall, so a frontier in
  the next room never gives a goal on this side of the wall.
* The house ends by itself (about 240 s). A 310 s cap per world keeps both worlds
  (house and the unknown bonus world) inside the 10 minute total.

### Task 2: navigation with moving trash cans (`task2.py`)
* AMCL pose, A* on our Task 1 map, path follower, a LiDAR layer for unmapped
  obstacles. Cells a beam passes through are cleared, so moving cans leave no trail.
* **Learned can motion.** LiDAR hits away from mapped walls are grouped and tracked.
  Each moving can gets a pattern that outlives its track: a lane (axis by PCA, both
  turning ends, speed) or a circle (least squares fit, radius, turn rate). An end the
  can turns at out of view is worked out from the time it was away.
* **Wait spot out of reach.** The robot stops where the can can not reach it: the
  can's line plus the measured can radius, the robot radius and a 0.20 m gap. No
  fixed distance; it never waits on the can's line of movement.
* **Timed crossing.** For every start time over the next 40 s, the robot's drive
  through the can's area is checked against the predicted can position, for both a
  fast and a slow robot. It starts only when the whole crossing clears the can, then
  drives through at full speed without stopping or backing in the area.
* **Path shape.** A* gets an extra cost where the robot can not stand, so it crosses
  a lane square on and finds wait spots between crossings (a two stage crossing at
  the bottom left door, where the course lane ends inside the doorway).
* **The can's own clock.** Each can's speed is measured in sim time and in wall time; the
  steadier one is used (the course script moves the cans on a wall clock timer, and the
  real time factor drifts). A lane end is only taken once the can is seen going away
  from it, is never short of a place the can was seen, and never past the mapped wall.
* **Go round first.** A lane ahead is planned round once with its area as a wall; the
  way round is taken if it is at most 1.5 times (and 6 m) longer.
* **Recovery.** Scan to map fit check, whole map relocalization after a throw, IMU
  tilt check (stop, back off a low shelf, relocalize once level).

### Task 2 bonus: RRT* local replanner (`task2_bonus.py`)
* Built on task2.py (the same moving can handling). When an obstacle blocks the global
  A* path, RRT* plans from the robot to the first free path point past the block
  (choose parent within `r = min(1.5 sqrt(log n / n), 0.9 m)`, rewiring with cost
  passed down the subtree), shortcut smoothing removes extra waypoints, and the result
  is joined onto the rest of the A* path.
* Time budget after the first solution, the tree on `/rrt_tree` and the local path on
  `/local_plan` for RViz.

### Task 3: search and localize (`task3.py`)
* The map is known, so the robot picks viewpoints that together see the whole floor
  (most new floor per second of driving and spinning), then visits them in shortest
  route order (nearest neighbour, then 2 opt on real path lengths). Each part of the
  house is finished before the next. A spin at each viewpoint; the tour is replanned
  when the LiDAR shows part of a planned view is hidden (the cricket ball).
* HSV detection with shape checks, pinhole bearing at the image time stamp, LiDAR
  range along the bearing (circle fit, the LiDAR object must sit on the camera ray)
  with the image size as a cross check.
* One Kalman filter per colour. The first LiDAR fix replaces an estimate made from the
  camera alone. Scan to map alignment corrects the camera pose before each sighting.
  Results on `/red_pos`, `/green_pos`, `/blue_pos`; at the end the robot stands still
  and keeps publishing them.
* Static cans are LiDAR obstacles that A* plans around (Task 3 is graded with static
  obstacles only).
* Separate threads for driving, LiDAR and camera.

## Results (Gazebo, sim time, final files, Dec 3)

| Task | Result |
|---|---|
| Task 1 | House: 98.0 m^2 in 233 s, ending by itself. Test world of our own (about 117 m^2, 8 rooms): 118.0 m^2 by 299 s |
| Task 2 | Course moving cans: goals in 68.5 s and 101.2 s, zero contacts |
| Task 2 bonus | Course moving cans: goals in 74.5 s and 119.0 s, zero contacts; 5 RRT* replans (394 to 582 nodes, 0.25 to 0.40 s), rewiring shortened 4 of 5 |
| Task 3 | All three balls in 182.4 s: red 0.06 m, blue 0.02 m, green 0.13 m off (0.10 m of the green error is the course map, `BUG_LOG.txt` Note 37) |

Offline closed loop tests (our nodes, our map, ray cast LiDAR, contacts counted) are in
`BUG_LOG.txt`.

## Credits
* Ideas taken from my own drone SLAM project (Veg), rewritten in Python, no code
  copied: pinhole model and depth to 3D, EKF style fusion, multi view fusion, separate
  threads, scan to map alignment (2D version of its ICP odometry), the IMU as a second
  sensor.
* ME 597 Lab 3 (A*, path follower) and Lab 4 (ball detector, Kalman filter).
