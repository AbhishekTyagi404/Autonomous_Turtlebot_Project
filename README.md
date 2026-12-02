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
| Task 3 | `ros2 launch turtlebot3_gazebo navigator.launch.py spawn_objects:=true` (with moving cans: `pkill -f lib/turtlebot3_gazebo/static_obstacles_task3`, then `python3 dynamic_obstacles.py`) |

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
* A 280 s cap per world keeps both worlds (house + unknown bonus world) inside the
  10 minute total.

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
* When a static obstacle blocks the global A* path, RRT* plans from the robot to the
  first free path point past the block (choose parent within
  `r = min(1.5 sqrt(log n / n), 0.9 m)`, rewiring with cost passed down the subtree),
  and the result is joined onto the rest of the A* path.
* Time budget after the first solution, the tree on `/rrt_tree` and the local path on
  `/local_plan` for RViz.

### Task 3: search and localize (`task3.py`)
* Greedy next best view tour over the known map, a spin at each viewpoint, replanned
  when the LiDAR shows part of the planned view is hidden.
* HSV detection with shape checks, pinhole bearing at the image time stamp, LiDAR
  range along the bearing (circle fit) with the image size as a cross check.
* One Kalman filter per colour; scan to map alignment corrects the camera pose before
  each sighting. Results on `/red_pos`, `/green_pos`, `/blue_pos`.
* Separate threads for driving, LiDAR and camera.
* Moving cans: the same code as Task 2 (learned lanes and circles, wait spots, timed
  crossing). Viewpoints and closer look spots are never placed where a can passes.

## Results so far (Gazebo, sim time)

| Task | Result |
|---|---|
| Task 1 | Whole house, 98.9 m^2, in 259 s, ending by itself |
| Task 2 | Static cans: 55 to 70 s per goal. Course moving cans (Dec 1, RTF about 0.45): goals reached in 56.7 to 60.0 s (top right room) and 99.9 to 119.0 s (bottom left room), zero contacts |
| Task 2 bonus | 20 of 20 RRT* replans in Gazebo, 0.20 to 0.37 s each, rewiring shortened 14 of 20 |
| Task 3 | All 3 balls in 251.2 s without moving cans and 437.9 s with the course moving cans; errors 0.01 to 0.23 m (one run placed red on the cricket ball, under study) |

Offline closed loop tests (the task2 node, our map, ray cast LiDAR, contacts counted)
are in `BUG_LOG.txt`, Changes 24 to 29 and Bug 28. At the course lane speeds for RTF 0.5 to 1.0 there
were no contacts; at RTF 0.42 the door lane can not be passed without a touch on any
path (the can's end sits in the 0.8 m doorway).

## Credits
* Ideas taken from my own drone SLAM project (Veg), rewritten in Python, no code
  copied: pinhole model and depth to 3D, EKF style fusion, multi view fusion, separate
  threads, scan to map alignment (2D version of its ICP odometry), the IMU as a second
  sensor.
* ME 597 Lab 3 (A*, path follower) and Lab 4 (ball detector, Kalman filter).
