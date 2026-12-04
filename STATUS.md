# Project status (Dec 4, 2026, 00:15)

Final files: task1 `ffe1ef69`, task2 `cdf215fd`, task2_bonus `66295b59`,
task3 `1439fff6`, map.yaml `37fa9fc1`, map.pgm `b35c4059` (see `MD5SUMS.txt`).
Details of every bug and test: `BUG_LOG.txt`. Rules and grading:
`PROJECT_INSTRUCTIONS.md`.

## Where each part stands

| Part | Points | State | Proof |
|---|---|---|---|
| Task 1 mapping | 36 | Done, video recorded | House: 98.0 m^2 in 233 s, ends by itself |
| Task 1 bonus (unknown world) | +10 | Done as far as we can test | Test world of our own (8 rooms, about 117 m^2): 118.0 m^2 by 299 s; 310 s cap per world |
| Task 2 moving cans | 18 | Done, video recorded | Course moving cans: 63.6 s, 106.2 s, 107.0 s, zero contacts (1857 lines after Change 43) |
| Task 2 bonus RRT* | +10 | Done, video recorded | 7 RRT* replans with rewiring and smoothing, zero contacts |
| Task 3 search | 36 | Done, video recorded | All three balls in 182.4 s; errors 0.02 to 0.13 m |
| Task 3 speed bonus | +10/+5/+3 | Done | 182 s; ranked against the class |
| Slides (5 to 7, PDF) | 20 | Next (Dec 4) | |

## Course answers that set the test setup

* Piazza (Dec 3): Task 2 is graded with moving obstacles only, Task 3 with static
  obstacles. task3.py holds no moving can code (Change 40).
* Piazza @54: Task 1 has 10 minutes in total for both worlds, in sim time.
* Piazza @57: AMCL runs at 1 to 2 Hz with the moving cans; odometry is used between
  AMCL updates (Change 33).

## Known limits

1. Green reads about 0.13 m short in x. The course map walls near green sit 0.10 m
   from the real walls (Note 37); no fix that would need ground truth.
2. Task 3 drives to a camera only blob for a closer look; a far blob can be off by
   about 2 m and costs 20 to 30 s before the LiDAR fix.

## Left to do

1. Slides (5 to 7, PDF) and code walkthrough notes.
2. Final package: map.pgm, map.yaml, task1.py, task2.py, task2_bonus.py, task3.py only
   (test tools stay out).
3. Dry run of the presentation before Dec 9.
