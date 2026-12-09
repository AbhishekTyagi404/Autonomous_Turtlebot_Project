# Project status (Dec 8, 2026)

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
| Task 3 search | 36 | Done, video recorded | All three balls in 182.4 s; errors 0.02 to 0.13 m (full credit limit 0.1825 m) |
| Task 3 speed bonus | +10/+5/+3 | Done | 182 s; ranked against the class |
| Slides (5 to 7, PDF) | 20 | Draft done, cutting to 7 | Due Fri 12/11, 11:30 am (own Gradescope entry) |

## Course answers that set the test setup

* Piazza (Dec 3): Task 2 is graded with moving obstacles only, Task 3 with static
  obstacles. task3.py holds no moving can code (Change 40).
* Piazza @54: Task 1 has 10 minutes in total for both worlds, in sim time.
* Piazza @57: AMCL runs at 1 to 2 Hz with the moving cans; odometry is used between
  AMCL updates (Change 33).
* Piazza @61: the Task 2 bonus is graded with the moving cans (our bonus video uses
  them). No autograder; keep the files under lab4/. Videos go in the same submission.
* Piazza @66: task files, map files and videos in one submission; slides separately.
* Task 3: full credit within 0.1825 m, none beyond 1.5 m; time and accuracy are
  graded independently.
* Task 2: can speeds similar to the script (0.35, 0.22 m/s) at other locations;
  goals are free of obstacles. Nothing about the cans is hard coded.

## Known limits

1. Green reads about 0.13 m short in x. The course map walls near green sit 0.10 m
   from the real walls (Note 37); no fix that would need ground truth.
2. Task 3 drives to a camera only blob for a closer look; a far blob can be off by
   about 2 m and costs 20 to 30 s before the LiDAR fix.

## Left to do

1. Slides: cut to 7, export PDF, submit by Fri 12/11 11:30 am.
2. Code submission: map.pgm, map.yaml, task1.py, task2.py, task2_bonus.py, task3.py
   and the four videos (test tools stay out).
3. Dry run of the presentation.
