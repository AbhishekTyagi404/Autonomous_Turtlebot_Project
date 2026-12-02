# Project status (Dec 1, 2026, 20:30)

Snapshot files: task1 `6f833cb9`, task2 `bbf9f3f8`, task2_bonus `afdc5551`,
task3 `9cac3a09`, map.yaml `37fa9fc1`, map.pgm `b35c4059` (see `MD5SUMS.txt`).
Details of every bug and test: `BUG_LOG.txt`. Rules and grading:
`PROJECT_INSTRUCTIONS.md`.

## Where each part stands

| Part | Points | State | Proof so far |
|---|---|---|---|
| Task 1 mapping | 36 | Done | Whole house, 98.9 m^2 in 259 s, ends by itself |
| Task 1 bonus (unknown world) | +10 | Done as far as we can test | Only the house exists to test; 280 s cap per world |
| Task 2 moving cans | 18 | Works | Course cans, Dec 1: goals in 56.7 s and 119.0 s, zero contacts (counter running); newest file needs one confirming run |
| Task 2 bonus RRT* | +10 | Done | 20 of 20 replans in Gazebo, video done |
| Task 3 search | 36 | Works, accuracy to improve | Dec 1: all 3 balls in 251.2 s (no moving cans) and 437.9 s (course moving cans) |
| Task 3 speed bonus | +10/+5/+3 | To improve | 251 s; ranked against the class |
| Videos | required | Task 1 and bonus done | All tasks to be recorded in one session |
| Slides (5 to 7, PDF) | 20 | Not started | |

## What we are facing

1. **Task 3, red ball placed on the cricket ball.** In one run red was published at
   (-4.81, -2.00), next to the orange cricket ball, about 1 m from the real ball at
   (-5.0, -3.0). The next run had red right (0.05 m). Seen past the cricket ball, red
   gets the wrong range from some viewpoints. To reproduce and fix offline.
2. **Task 3 accuracy.** Green reads 0.12 to 0.17 m short in x in every run; blue was
   0.23 m off once.
3. **Task 3 with moving cans.** The Task 2 moving can logic is in task3.py now. Crossing
   the x = -2.5 lane in its middle at RTF about 0.45 leaves no safe gap (the can moves
   0.77 to 0.95 m/s in sim time), so after 60 s the best moment is taken.
4. **Total time.** All three tasks must run in 20 minutes: Task 1 up to about 9 min for
   both worlds, Task 3 4 to 7 min. Task 1 may stop once the map stops growing.
5. **Test setup (not our code).** `static_obstacles.py` and `static_obstacles_task3.py`
   keep putting the cans back at fixed spots every 0.1 s. With `dynamic_obstacles.py`
   running too, the same can jumps between two places. For tests with moving cans the
   static script is stopped first (`pkill -f lib/turtlebot3_gazebo/static_obstacles`).

## What to fix, in order

1. Task 3: red behind the cricket ball, green and blue error, then search time.
2. Task 1: stop when the map stops growing (coverage curve from one run first).
3. Gazebo session: record all task videos in one go.
4. Slides (5 to 7, PDF) and code walkthroughs.
5. Ask on Piazza: moving cans in Task 3? Is `dynamic_obstacles.py` run with
   `static_obstacles:=true` at grading?
6. Final package: map.pgm, map.yaml, task1.py, task2.py, task2_bonus.py, task3.py only
   (test tools stay out).
