# Project status (Nov 28, 2026, 20:00)

Snapshot files: task1 `6f833cb9`, task2 `a1757447`, task2_bonus `afdc5551`,
task3 `1f1ab4b2`, map.yaml `37fa9fc1`, map.pgm `b35c4059` (see `MD5SUMS.txt`).
Details of every bug and test: `BUG_LOG.txt`. Rules and grading:
`PROJECT_INSTRUCTIONS.md`.

## Where each part stands

| Part | Points | State | Proof so far |
|---|---|---|---|
| Task 1 mapping | 36 | Done | Whole house, 98.9 m^2 in 259 s, ends by itself |
| Task 1 bonus (unknown world) | +10 | Done as far as we can test | Only the house exists to test; 280 s cap per world |
| Task 2 moving cans | 18 | Works, needs one confirming run | Course cans at RTF about 0.5: both lanes learned, goals reached in 111 and 135 s; contacts not yet counted |
| Task 2 bonus RRT* | +10 | Done | 20 of 20 replans in Gazebo, video done |
| Task 3 search | 36 | Works, needs updates | All 3 balls in 261.6 s; green 0.17 m off; no moving can logic yet |
| Task 3 speed bonus | +10/+5/+3 | Not competitive yet | 261.6 s; ranked against the class |
| Videos | required | Task 1 and bonus done | Task 2 (moving cans) and Task 3 still to record |
| Slides (5 to 7, PDF) | 20 | Not started | |

## What we are facing

1. **Task 2, bottom left door (x = -2.5 lane).** The course can's lane ends inside the
   0.8 m doorway. At RTF about 0.5 the best crossing passes the can at about
   0.48 m, right at the contact distance (about 0.45 m). The robot reaches the goal,
   but a touch there is possible. At RTF 1 it is clear. Grading RTF is unknown.
2. **Task 2, waiting time.** Waits of 40 to 48 s at the lanes in the last Gazebo run
   (a missed best moment). Fixed in `a1757447` (checks every tick), not yet seen in
   Gazebo.
3. **Task 2, old code in the way.** The older "can going round" gate stopped the
   robot 10 s and planned a 15 m detour at a learned lane. Switched off near learned
   cans in `a1757447`, not yet seen in Gazebo.
4. **Contacts not measured.** The IMU jolt count was noise (the robot's own starts
   and stops); threshold raised to 15 m/s^2. The `/bumper_collisions` counter log
   was empty the first time (needs `2>&1` before `tee`).
5. **Task 3 has none of the Task 2 moving can logic.** If grading puts moving cans
   in Task 3, it will be hit.
6. **Task 3 accuracy and time.** Green reads 0.13 to 0.17 m short in x; 261.6 s total.
7. **Old moving can code still inside task2.py** (about 400 lines of the previous
   dodge logic). Works as a fallback; can be removed later to make the file easier
   to explain.

## What to fix, in order

1. **Gazebo run of task2 `a1757447`** with the course cans and the contact counter
   (`python3 ~/count_contacts.py 2>&1 | tee ~/contacts.log`): top right goal, then
   bottom left. Check waits are shorter and count contacts.
2. **Ask on Piazza** (follow up on @55): moving cans in Task 3 too? RTF of grading
   runs?
3. **Task 3:** copy the Task 2 crossing logic in, fix green's x error, aim under 200 s.
4. **Timing check:** all three tasks under 20 minutes in total.
5. **Videos:** Task 2 with moving cans, Task 3.
6. **Slides** (5 to 7, PDF) and code walkthroughs for Tasks 2 and 3.
7. **Optional clean up:** remove the old dodge code from task2.py, rerun all tests.
8. **Final package:** map.pgm, map.yaml, task1.py, task2.py, task2_bonus.py,
   task3.py only (test tools stay out).
