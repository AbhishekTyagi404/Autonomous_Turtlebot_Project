#!/usr/bin/env python3
"""ME 597 Final Project - Task 2 BONUS: A* global path + RRT* local replanning.

Same navigator as task2.py (moving cans included). The difference: when an obstacle
that is not on the map blocks the global path, the blocked stretch is replanned
LOCALLY with RRT* (sampling, choose best parent, rewire, then shortcut smoothing) in a
window around it, and the RRT* path is joined back onto the global A* path. A*
replanning of the whole path is only the fallback when RRT* finds nothing.
The RRT* tree and path are published on /rrt_tree and /local_plan for RViz.

Builds on the Lab 3 navigator (A* on the inflated map + look-ahead path follower):
  * the map saved in Task 1 (turtlebot3_gazebo/maps/map.yaml) is loaded with a
    relative path and inflated for planning,
  * AMCL (started by navigator.launch.py) gives the robot pose through TF,
  * goals arrive on /move_base_simple/goal (RViz "2D Goal Pose") and are handled
    one after another,
  * LiDAR hits that are not on the map (e.g. trash cans) are added to an obstacle
    layer; when they block the current path, A* replans around them,
  * a LiDAR safety check stops forward motion before a collision,
  * moving cans: each one's motion is learned from the LiDAR (a lane with two
    turning ends, or a circle). The robot waits at a spot where the can can not
    reach it, picks a start time when the whole crossing fits between the can's
    passes, then crosses at full speed without stopping or backing in its way,
  * the IMU shows a tilt (hit, or stuck on something low): stop, back off if
    needed, relocalize once level.
"""

import heapq
import math
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Path
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener


# ---------------------------------------------------------------- tunables
MAP_NAME = 'map'
INFLATE = 0.22           # hard clearance from mapped walls for the robot centre (m)
SOFT_ZONE = 0.45         # mapped walls closer than this make cells more expensive (m)
SOFT_WEIGHT = 4.0
OBST_INFLATE = 0.32      # clearance from obstacles seen only by the LiDAR (m)
OBST_INFLATE_TIGHT = 0.21  # fallback clearance from obstacles when the normal one leaves no path (m)
INFLATE_TIGHT = 0.17     # fallback clearance from mapped walls (m)
OBST_RANGE = 3.0         # only LiDAR hits closer than this are used for obstacles (m)
OBST_MAP_GAP = 0.10      # hits this close to a mapped wall are the wall, not a new obstacle (m)
OBST_HITS = 3            # hits needed before a cell counts as an obstacle
OBST_FORGET = 30.0       # obstacles not seen again for this long are forgotten (s)
CHECK_AHEAD = 2.5        # replan if the next this-many metres of path are blocked (m)

MAX_LIN = 0.26           # m/s (waffle max is 0.26)
MAX_ANG = 1.8            # rad/s (waffle max is 1.82)
LOOKAHEAD = 0.35         # m
ROTATE_IN_PLACE = math.radians(50)
GOAL_TOL = 0.12          # m
YAW_TOL = 0.12           # rad
FRONT_STOP = 0.28        # m from the LiDAR
FRONT_HALF_ANGLE = math.radians(30)
STUCK_TIME = 5.0         # s
LOC_STD_MAX = 0.35       # m; LiDAR obstacles are only added while AMCL is at least this confident
FORCE_RANGE = 0.8        # m; when blocked, hits this close in front are added as obstacles no matter what
CLEAR_MARGIN = 0.12      # m; LiDAR beams erase obstacle cells up to this far short of their hit
REPLAN_MIN_GAP = 1.0     # s between replans, unless the block is close ahead
NEAR_BLOCK = 1.0         # m; a block this close ahead is handled at once
YIELD_TIME = 4.0         # s to wait for a moving obstacle before taking a long detour
DETOUR_RATIO = 1.5       # a new path longer than this x the old one (plus 2 m) counts as a long detour
# relocalization (AMCL lost, e.g. after a moving can shoved the robot)
RELOC_MAP_NAME = 'sync_classroom_map'   # the map AMCL localizes on
LOST_STD = 0.45          # m; AMCL std above this for LOST_TIME means AMCL is lost
LOST_TIME = 1.0          # s
RELOC_RADIUS = 1.5       # m; search this far around each guess
RELOC_STEP = 0.10        # m
RELOC_YAW = math.radians(30)
RELOC_YAW_STEP = math.radians(3)
RELOC_HIT = 0.08         # m; a beam end this close to a mapped wall counts as matched
RELOC_MIN_SHARE = 0.60   # share of matched beams needed to trust the new pose
RELOC_GAP = 15.0         # s between relocalizations
RELOC_PRIOR_W = 0.10     # share of matched beams a fit loses per metre away from the odometry pose
GOOD_STD = 0.25          # m; AMCL this sure: remember its map -> odom as the odometry guess
FIT_LOST = 0.20          # share of beams on map walls below this means the pose is wrong
FIT_LOST_TIME = 1.5      # s the fit must stay that low (moving cans hide a few beams)
RELOC_GAP_LOST = 3.0     # s between tries while the scan does not fit the map
GLOBAL_STEP = 0.25       # m; grid of the whole map search
GLOBAL_YAW_STEP = math.radians(6)
GLOBAL_HIT = 0.25        # m; looser hit distance for the coarse whole map search
GLOBAL_KEEP = 8          # best coarse places that get the fine search
GLOBAL_PRIOR_W = 0.03    # a shove can move the robot metres: weak odometry preference
GLOBAL_MARGIN = 0.10     # the best place must beat the best other place by this share
RELOC_SURE = 0.85        # a near fit below this is checked against the whole map search
GLOBAL_MIN_SHARE = 0.70  # and fit at least this well
# moving obstacles (dynamic_obstacles.py moves the cans by placing them, so a can that
# reaches the robot throws it: they must be seen coming and kept away from)
NEW_OBST_GAP = 0.15      # m; a beam end this far from every mapped wall is something new
TRACK_RANGE = 3.5        # m; new hits closer than this are grouped and tracked
TRACK_GAP = 0.25         # m; neighbouring beam ends further apart than this start a new group
TRACK_MAX_SIZE = 1.0     # m; bigger groups are not a can
TRACK_MATCH = 0.5        # m; a group this close to a track's predicted place is that track
TRACK_WINDOW = 1.2       # s of positions a track's velocity is fitted over
TRACK_MIN_SPAN = 0.6     # s of positions needed before a velocity is trusted
TRACK_FORGET = 1.0       # s unseen before a track is dropped
MOVING_SPEED = 0.25      # m/s; a track this fast is moving (a static box reads up to 0.17)
MOVING_MIN_N = 4
SLOW_WINDOW = 2.0        # s; a slower can counts as moving when it keeps going for this long:
SLOW_NET = 0.30          # m moved in a straight run within SLOW_WINDOW (a box seen from a new
                         # side shifts by at most its own size, and not steadily)
SLOW_SPEED = 0.10        # m/s; the slowest moving can handled
MOVING_MEMORY = 3.0      # s a track that has moved still counts as moving (it may turn round)
DODGE_BACK = 0.15        # m/s backing away
DETOUR_RATIO = 1.5       # a way round a can's area is taken if at most this much longer ...
DETOUR_EXTRA = 6.0       # ... and at most this many metres longer
YIELD_CLEAR_TIME = 1.0   # s the old path must stay clear before leaving YIELD

# learned motion patterns of moving cans (lane back and forth, or circle), and timed crossing
PAT_KEEP = 40.0          # s of positions kept per pattern
PAT_FORGET = 300.0       # s unseen before a pattern is dropped
LANE_END_PAD = 0.15       # m (+ 0.2 s of can travel) the band reaches past a lane's ends
PAT_PARTIAL_FORGET = 8.0 # s unseen before a pattern still being learned is ignored
CLOCK_SAMPLES = 8        # straight runs of a can before its clock (sim or wall) is chosen
CLOCK_RATIO = 0.7        # the wall clock is used when its speed spread is below 0.7 x sim's
SHOVE_ACC = 30.0         # m/s^2: a hit that moves the robot (odometry does not see it):
                         # tracks and partial patterns are reset, else walls look like movers
PAT_JOIN = 0.35          # m; a new moving track this close to a pattern's swept line is that can
LANE_RMS = 0.12          # m; spread across the motion axis below this means a lane
LANE_MIN_SPAN = 0.8      # m seen along the axis before a lane is fitted
TURN_CONFIRM = 0.5       # m a can must be seen going away from a turning point before it counts
CIRCLE_R_MAX = 2.5       # m; a circle fit larger than this is a lane
CIRCLE_RES = 0.06        # m; rms distance of the positions from a fitted circle
CIRCLE_COVER = 150       # deg of the circle seen before it counts as learned
CAN_R_MIN = 0.25         # m; the course trash can (models/trash_can mesh) is round, radius
                         # 0.23 to 0.25 m up to robot height (wider only above 0.4 m: lid
                         # rim and handles), so the LiDAR reading is about right
ROBOT_R = 0.24           # m; waffle base, centre (wheel axle) to its far corner
REACT_T = 0.3            # s of timing error allowed for (scan delay, control step, phase error)
CLEAR_EXTRA = 0.05       # m added to every clearance
WAIT_GAP = 0.15          # m between robot and can bodies when the can passes a robot standing
                         # still (no timing error there: the can stays on its line or circle)
WAIT_EXTRA = 0.10        # m; the wait spot is this much further out than that
CROSS_LOOK = 4.0         # m of path ahead checked for a can's swept area
CROSS_V_LO = 0.21        # m/s; the crossing must be safe for a slow robot ...
CROSS_V_HI = 0.26        # ... and a fast one (being early is as bad as being late)
CROSS_DT = 0.1           # s; time step of the crossing check
CROSS_TAU_STEP = 0.2     # s between start times tried
CROSS_SEARCH = 40.0      # s of start times searched
LEARN_MAX = 40.0         # s waited for a full cycle before using the partial pattern
TAKE_BEST_AFTER = 60.0   # s waited with no safe window before taking the best one there is
CROSS_CHECK_GAP = 0.3    # s between crossing checks while waiting
TIGHT_GAP = 0.12         # m between bodies accepted when no window has the full clearance
BAND_COST_IN = 50.0      # extra A* cost per cell where the robot can not stand (closer than
                         # wclr): the path keeps that stretch short and finds places to wait
BAND_COST = 4.0          # extra A* cost per cell on a learned can's line, falling to 0 at its
                         # clearance + BAND_OUT: the path crosses square on, keeps away from
                         # the line, and has spots outside the area to wait at where it can
BAND_OUT = WAIT_EXTRA + 0.15
BAND_COST_MID = 20.0     # extra A* cost per cell inside a lane's area at its middle, 0 near its ends
BAND_END_ZONE = 0.5      # m; this close to a lane end costs 0.6 x BAND_COST_MID (end position unsure)

# IMU: tilt (hit, or driving onto something low the LiDAR can not see) and jolts
TILT_MAX = math.radians(6)
TILT_TIME = 0.3          # s tilted before it counts
LEVEL_TIME = 1.0         # s level again before relocalizing
TILT_BACK_AFTER = 2.0    # s still tilted: back off (stuck on a low shelf)
TILT_BACK_TIME = 2.0     # s of backing off per try

# ---------------------------------------------------------------- tunables: RRT* local replanning
LOCAL_WINDOW = 5.0       # m of global path ahead that the local replanner may replace
LOCAL_PAST = 0.6         # m; the local goal is this far past the end of the blocked stretch
RRT_PAD = 1.5            # m; the sampling box is the start/goal box grown by this much
RRT_ITERS = 3000         # samples at most
RRT_AFTER_FIRST = 1200   # samples kept improving the path after the first solution
RRT_TIME_AFTER_FIRST = 0.35  # s of wall time spent improving after the first solution
RRT_TIME_MAX = 1.2       # s of wall time before giving up on a local path
RRT_STOP_DIST = 1.2      # m: stop the robot while planning if the block is this close
RRT_STEP = 0.35          # m; longest new edge (steer)
RRT_GOAL_BIAS = 0.10     # share of samples drawn at the local goal
RRT_GAMMA = 1.5          # neighbour radius r = min(RRT_GAMMA * sqrt(log n / n), RRT_R_MAX)
RRT_R_MAX = 0.9          # m

MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
         (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def clean_walls(occ):
    """One isolated occupied pixel is map noise and can close a doorway once inflated."""
    n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                     borderType=cv2.BORDER_CONSTANT)
    return occ & (n > 1)


def load_map(name):
    """Read <package>/maps/<name>.yaml and its image with relative paths only."""
    maps_dir = get_package_share_directory('turtlebot3_gazebo') + '/maps'
    meta = {}
    with open(maps_dir + '/' + name + '.yaml') as f:
        for line in f:
            if ':' in line and not line.strip().startswith('#'):
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()
    res = float(meta['resolution'])
    origin = [float(v) for v in meta['origin'].strip('[]').split(',')]
    occ_th = float(meta.get('occupied_thresh', 0.65))
    free_th = float(meta.get('free_thresh', 0.25))
    negate = int(meta.get('negate', 0))
    img = cv2.imread(maps_dir + '/' + meta['image'].strip('"\''), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError('could not read map image ' + meta['image'])
    img = img[::-1].astype(np.float32)          # row 0 = bottom of the map, like /map
    p = img / 255.0 if negate else (255.0 - img) / 255.0   # probability occupied
    occ = p > occ_th
    free = p < free_th
    return occ, free, res, origin[0], origin[1]


class Planner:
    """Static map + LiDAR obstacle layer, A* (Lab 3) on the combined inflated grid."""

    def __init__(self, occ, free, res, ox, oy):
        self.occ, self.res, self.ox, self.oy = occ, res, ox, oy
        self.h, self.w = occ.shape
        walls = clean_walls(occ) | ~free             # unknown counts as wall
        self.static_normal = cv2.dilate(walls.astype(np.uint8),
                                        disc(int(math.ceil(INFLATE / res)))).astype(bool)
        self.static_tight = cv2.dilate(walls.astype(np.uint8),
                                       disc(int(math.ceil(INFLATE_TIGHT / res)))).astype(bool)
        self.static_blocked = self.static_normal
        self.near_wall = cv2.dilate(walls.astype(np.uint8),
                                    disc(int(math.ceil(OBST_MAP_GAP / res)))).astype(bool)
        d = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 3) * res
        soft = np.clip((SOFT_ZONE - d) / (SOFT_ZONE - INFLATE), 0.0, 1.0)
        self.base_cost = (1.0 + SOFT_WEIGHT * soft).astype(np.float32)
        self.cost = self.base_cost.ravel().tolist()
        self.trail_block = None          # when set: moving cans' areas are walls for A* (detour)
        self.band_key = None

        self.hits = np.zeros((self.h, self.w), np.int16)
        self.last_seen = np.zeros((self.h, self.w), np.float64)
        self.obst_r = int(math.ceil(OBST_INFLATE / res))
        self.blocked = self.static_blocked.copy()

    def to_cell(self, x, y):
        return int((y - self.oy) // self.res), int((x - self.ox) // self.res)

    def to_world(self, r, c):
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def cells(self, xs, ys):
        """Rows and columns of the points that fall on the map."""
        rows = ((ys - self.oy) // self.res).astype(int)
        cols = ((xs - self.ox) // self.res).astype(int)
        ok = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
        return rows[ok], cols[ok]

    def add_scan(self, xs, ys, now):
        """Add LiDAR hit points (map frame). Returns True if the obstacle layer changed."""
        rows, cols = self.cells(xs, ys)
        new = ~self.near_wall[rows, cols]
        rows, cols = rows[new], cols[new]
        before = self.hits >= OBST_HITS
        np.add.at(self.hits, (rows, cols), 1)
        np.minimum(self.hits, 20, out=self.hits)
        self.last_seen[rows, cols] = now
        self.hits[(self.hits > 0) & (now - self.last_seen > OBST_FORGET)] = 0
        after = self.hits >= OBST_HITS
        if np.array_equal(before, after):
            return False
        obst = cv2.dilate(after.astype(np.uint8), disc(self.obst_r)).astype(bool)
        self.blocked = self.static_blocked | obst
        return True

    def force_obstacle(self, xs, ys, now):
        """Add hit points as obstacles directly, skipping the wall-gap and hit-count checks."""
        rows, cols = self.cells(xs, ys)
        self.hits[rows, cols] = np.maximum(self.hits[rows, cols], OBST_HITS + 5)
        self.last_seen[rows, cols] = now
        self.set_obstacle_clearance(OBST_INFLATE)
        return int(rows.size)

    def set_obstacle_clearance(self, radius, tight_walls=False):
        self.static_blocked = self.static_tight if tight_walls else self.static_normal
        self.obst_r = int(math.ceil(radius / self.res))
        obst = cv2.dilate((self.hits >= OBST_HITS).astype(np.uint8), disc(self.obst_r)).astype(bool)
        self.blocked = self.static_blocked | obst

    def clear_obstacles(self, older_than=None):
        """Forget LiDAR obstacles (all, or only those not seen since `older_than`)."""
        if older_than is None:
            self.hits[:] = 0
        else:
            self.hits[self.last_seen < older_than] = 0
        self.set_obstacle_clearance(OBST_INFLATE)

    def obstacle_cells(self):
        return int(np.count_nonzero(self.hits >= OBST_HITS))

    def nearest_free(self, r, c, max_r=20):
        if self.inside(r, c) and not self.blocked[r, c]:
            return r, c
        r0, r1 = max(0, r - max_r), min(self.h, r + max_r + 1)
        c0, c1 = max(0, c - max_r), min(self.w, c + max_r + 1)
        cand = np.argwhere(~self.blocked[r0:r1, c0:c1])
        if cand.size == 0:
            return None
        cand += (r0, c0)
        i = np.argmin((cand[:, 0] - r) ** 2 + (cand[:, 1] - c) ** 2)
        return int(cand[i, 0]), int(cand[i, 1])

    def grid_xy(self):
        """Map coordinates of every cell centre (cached)."""
        if getattr(self, '_xy', None) is None:
            self._xy = np.meshgrid(self.ox + (np.arange(self.w) + 0.5) * self.res,
                                   self.oy + (np.arange(self.h) + 0.5) * self.res)
        return self._xy

    def set_band(self, models):
        """Extra cost around the lines and circles of learned cans (see BAND_COST).
        Returns True if it changed."""
        def q(v):
            return tuple(np.round(np.atleast_1d(np.asarray(v, dtype=float)) / 0.2).astype(int).tolist())
        key = tuple((m['id'], m['kind'], q(m['clr'])) +
                    ((q(m['a']), q(m['b'])) if m['kind'] == 'lane' else (q(m['c']), q(m['R'])))
                    for m in models)
        if key == self.band_key:
            return False
        self.band_key = key
        extra = np.zeros((self.h, self.w), np.float32)
        if models:
            X, Y = self.grid_xy()
            for m in models:
                d = band_dist(m, X, Y)
                e = BAND_COST * np.clip(1.0 - d / (m['clr'] + BAND_OUT), 0.0, 1.0)
                inside = d < m['wclr'] + WAIT_EXTRA
                e = e + BAND_COST_IN * inside
                if m['kind'] == 'lane':
                    # a can passes the middle of its lane twice a period and an end only once
                    # (it turns there): crossing near an end leaves a much longer gap
                    (ax, ay), (bx, by) = m['a'], m['b']
                    dx, dy = bx - ax, by - ay
                    f = np.clip(((X - ax) * dx + (Y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
                    # and the last BAND_END_ZONE m before an end are avoided too: the turning point
                    # is read a little short, so the can can come back sooner than predicted
                    s_end = np.minimum(f, 1.0 - f) * math.hypot(dx, dy)
                    p = np.maximum(1.0 - np.abs(2.0 * f - 1.0), 0.6 * (s_end < BAND_END_ZONE))
                    e = e + BAND_COST_MID * p * inside
                extra = np.maximum(extra, e.astype(np.float32))
        self.cost = (self.base_cost + extra).ravel().tolist()
        return True

    def astar(self, start, goal):
        """A* with Euclidean heuristic (Lab 3), flat lists for speed. Returns cells or []."""
        h, w = self.h, self.w
        b = self.blocked
        if self.trail_block is not None:
            b = b | self.trail_block
            k = int(math.ceil(0.5 / self.res))         # the robot may stand at the edge of one
            r0, c0 = max(0, start[0] - k), max(0, start[1] - k)
            b[r0:start[0] + k + 1, c0:start[1] + k + 1] = self.blocked[r0:start[0] + k + 1,
                                                                       c0:start[1] + k + 1]
        blocked = b.ravel().tolist()
        cost = self.cost
        gr, gc = goal
        s, g_idx = start[0] * w + start[1], gr * w + gc
        INF = float('inf')
        g = {s: 0.0}
        parent = {s: -1}
        closed = set()
        heap = [(math.hypot(gr - start[0], gc - start[1]), 0.0, s)]
        while heap:
            _, gcur, i = heapq.heappop(heap)
            if i in closed:
                continue
            closed.add(i)
            if i == g_idx:
                break
            r, c = divmod(i, w)
            for dr, dc, step in MOVES:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= h or nc < 0 or nc >= w:
                    continue
                j = nr * w + nc
                if blocked[j] or j in closed:
                    continue
                if dr and dc and (blocked[r * w + nc] or blocked[nr * w + c]):
                    continue
                ng = gcur + step * cost[j]
                if ng < g.get(j, INF):
                    g[j] = ng
                    parent[j] = i
                    heapq.heappush(heap, (ng + math.hypot(gr - nr, gc - nc), ng, j))
        if g_idx not in parent:
            return []
        cells, i = [], g_idx
        while i != -1:
            cells.append(divmod(i, w))
            i = parent[i]
        return cells[::-1]

    def clear_rays(self, ox, oy, angles, dists):
        """Erase obstacle cells that LiDAR beams pass straight through.

        A moving obstacle leaves old cells behind; once a beam goes through them
        they are free again. Returns True if anything was erased.
        """
        if not np.any(self.hits):
            return False
        steps = np.arange(0.0, OBST_RANGE, self.res)
        reach = np.clip(dists - CLEAR_MARGIN, 0.0, OBST_RANGE)
        xs = ox + np.outer(np.cos(angles), steps)
        ys = oy + np.outer(np.sin(angles), steps)
        ok = steps[None, :] < reach[:, None]
        rows, cols = self.cells(xs[ok], ys[ok])
        marked = self.hits[rows, cols] > 0
        if not marked.any():
            return False
        self.hits[rows[marked], cols[marked]] = 0
        self.set_obstacle_clearance(OBST_INFLATE)
        return True

    def blocked_ahead(self, path, start_idx, length):
        """Distance along the path to the first blocked point within `length` m, or None."""
        travelled = 0.0
        for i in range(start_idx, len(path)):
            if i > start_idx:
                travelled += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                if travelled > length:
                    break
            r, c = self.to_cell(*path[i])
            if self.inside(r, c) and self.blocked[r, c]:
                return travelled
        return None


class ScanMatcher:
    """Finds where a LiDAR scan fits the map best: every candidate pose is scored by the
    share of beam ends that land on a mapped wall (distance field lookup), then the best
    one is polished with Gauss Newton. Same idea as the drone code's ICP odometry, in 2D."""

    def __init__(self, occ, res, ox, oy, free=None):
        walls = clean_walls(occ)
        self.res, self.ox, self.oy = res, ox, oy
        self.h, self.w = walls.shape
        self.dist = (cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * res).astype(np.float32)
        self.gx = cv2.Sobel(self.dist, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res)
        self.gy = cv2.Sobel(self.dist, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res)
        # places the robot can stand, for the whole map search (free, 0.2 m from walls)
        self.places = np.zeros((0, 2))
        if free is not None:
            room = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res
            k = max(1, int(round(GLOBAL_STEP / res)))
            ok = (free & (room > 0.20))[::k, ::k]
            rr, cc = np.nonzero(ok)
            self.places = np.stack([ox + (cc * k + 0.5) * res, oy + (rr * k + 0.5) * res], axis=1)

    def sample(self, xs, ys):
        c = ((xs - self.ox) / self.res).astype(np.int32)
        r = ((ys - self.oy) / self.res).astype(np.int32)
        ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
        r, c = np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)
        return (np.where(ok, self.dist[r, c], 1.0), np.where(ok, self.gx[r, c], 0.0),
                np.where(ok, self.gy[r, c], 0.0))

    def share(self, px, py, yaw, lx, ly):
        c, s = math.cos(yaw), math.sin(yaw)
        return float((self.sample(px + c * lx - s * ly, py + s * lx + c * ly)[0] < RELOC_HIT).mean())

    def search(self, guesses, lx, ly, prior=None, prior_w=RELOC_PRIOR_W):
        """Best (x, y, yaw, share) of the sensor near any of the guesses. Rooms and corridors
        repeat, so a fit far from the prior (odometry) pose must be clearly better to win."""
        k = max(1, len(lx) // 90)
        sx, sy = lx[::k], ly[::k]
        offs = np.arange(-RELOC_RADIUS, RELOC_RADIUS + 1e-6, RELOC_STEP)
        dx, dy = np.meshgrid(offs, offs)
        dx, dy = dx.ravel(), dy.ravel()
        best = (0.0, None)
        for gx0, gy0, gyaw in guesses:
            for dth in np.arange(-RELOC_YAW, RELOC_YAW + 1e-6, RELOC_YAW_STEP):
                th = gyaw + dth
                c, s = math.cos(th), math.sin(th)
                bx, by = c * sx - s * sy, s * sx + c * sy          # beams rotated, not moved
                X = gx0 + dx[:, None] + bx[None, :]
                Y = gy0 + dy[:, None] + by[None, :]
                score = (self.sample(X.ravel(), Y.ravel())[0].reshape(X.shape) < RELOC_HIT).mean(axis=1)
                if prior is not None:
                    score = score - prior_w * np.hypot(gx0 + dx - prior[0], gy0 + dy - prior[1])
                i = int(np.argmax(score))
                if score[i] > best[0]:
                    best = (float(score[i]), (gx0 + dx[i], gy0 + dy[i], th))
        if best[1] is None:
            return None
        x, y, th = self.refine(*best[1], lx, ly)
        return x, y, th, self.share(x, y, th, lx, ly)

    def search_global(self, lx, ly, prior=None):
        """For a robot thrown too far for search(): every free place on a 0.25 m grid, every
        6 deg, scored with a loose hit distance; the best few places get the fine search."""
        if len(self.places) == 0 or len(lx) < 10:
            return None
        k = max(1, len(lx) // 60)
        sx, sy = lx[::k], ly[::k]
        px, py = self.places[:, 0], self.places[:, 1]
        cands = []
        for th in np.arange(-math.pi, math.pi, GLOBAL_YAW_STEP):
            c, s = math.cos(th), math.sin(th)
            X = px[:, None] + (c * sx - s * sy)[None, :]
            Y = py[:, None] + (s * sx + c * sy)[None, :]
            score = (self.sample(X.ravel(), Y.ravel())[0].reshape(X.shape) < GLOBAL_HIT).mean(axis=1)
            if prior is not None:
                score = score - GLOBAL_PRIOR_W * np.hypot(px - prior[0], py - prior[1])
            for i in np.argsort(score)[-GLOBAL_KEEP:]:
                cands.append((float(score[i]), float(px[i]), float(py[i]), float(th)))
        cands.sort(reverse=True)
        keep = []
        for _, x, y, th in cands:                  # distinct places only
            if all(math.hypot(x - q[0], y - q[1]) > 1.0 for q in keep):
                keep.append((x, y, th))
            if len(keep) == GLOBAL_KEEP:
                break
        # fine search at each place on its own; a clear winner only (rooms repeat)
        fits = [f for f in (self.search([q], lx, ly, prior, GLOBAL_PRIOR_W) for q in keep) if f]
        if not fits:
            return None
        fits.sort(key=lambda f: -f[3])
        best = fits[0]
        others = [f[3] for f in fits[1:] if math.hypot(f[0] - best[0], f[1] - best[1]) > 1.0]
        if others and best[3] - others[0] < GLOBAL_MARGIN:
            return None
        return best

    def refine(self, x, y, th, lx, ly):
        for _ in range(15):
            c, s = math.cos(th), math.sin(th)
            d, gx, gy = self.sample(x + c * lx - s * ly, y + s * lx + c * ly)
            w = (d < 0.25).astype(np.float64)
            jt = gx * (-s * lx - c * ly) + gy * (c * lx - s * ly)
            J = np.stack([gx, gy, jt], axis=1) * w[:, None]
            step = -np.linalg.solve(J.T @ J + np.diag([1e-3, 1e-3, 1e-2]), J.T @ (d * w))
            x, y, th = x + step[0], y + step[1], th + step[2]
            if abs(step[0]) + abs(step[1]) < 1e-3 and abs(step[2]) < 1e-3:
                break
        return x, y, th


class MovingTracker:
    """Groups LiDAR hits that are not on the map and follows each group from scan to scan
    (in the odom frame, which is smooth) to estimate how fast it moves."""

    def __init__(self):
        self.tracks = []            # dicts: x, y, vx, vy, t, n, ...
        self.next_id = 0
        self.patterns = []          # learned motion of each moving can (see feed)
        self.next_pid = 0
        self.log = []               # messages for the node to print

    @staticmethod
    def groups(xs, ys):
        """Split beam ends (in beam order) into groups of neighbours. Returns index lists."""
        out, cur = [], [0] if len(xs) else []
        for i in range(1, len(xs)):
            if math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) > TRACK_GAP:
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        if len(out) > 1 and math.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) <= TRACK_GAP:
            out[0] = out.pop() + out[0]          # the group across the scan seam
        return [g for g in out if len(g) >= 3 and
                math.hypot(xs[g[0]] - xs[g[-1]], ys[g[0]] - ys[g[-1]]) < TRACK_MAX_SIZE]

    def update(self, xs, ys, t, sx=None, sy=None, tw=None):
        """xs, ys: new beam ends in odom, in beam order. Returns a mask of the beam ends that
        belong to moving tracks (kept out of the static obstacle layer)."""
        moving_mask = np.zeros(len(xs), dtype=bool)
        tw = t if tw is None else tw
        cents, wids = [], []
        gs = self.groups(xs, ys)
        for g in gs:
            cx, cy = float(np.mean(xs[g])), float(np.mean(ys[g]))
            wid = math.hypot(xs[g[0]] - xs[g[-1]], ys[g[0]] - ys[g[-1]])
            if sx is not None:
                # the LiDAR sees the near half of a round can: the mean of those points is
                # about 0.6 radius closer to the LiDAR than the centre
                dx, dy = cx - sx, cy - sy
                dn = max(math.hypot(dx, dy), 1e-6)
                cx, cy = cx + 0.6 * 0.5 * wid * dx / dn, cy + 0.6 * 0.5 * wid * dy / dn
            cents.append((cx, cy))
            wids.append(wid)
        used = set()
        for tr in self.tracks:
            dt = t - tr['t']
            if dt <= 1e-3:
                continue
            px, py = tr['x'] + tr['vx'] * dt, tr['y'] + tr['vy'] * dt
            best, bd = None, TRACK_MATCH
            for j, (cx, cy) in enumerate(cents):
                d = math.hypot(cx - px, cy - py)
                if j not in used and d < bd:
                    best, bd = j, d
            if best is None:
                continue
            used.add(best)
            cx, cy = cents[best]
            tr['x'], tr['y'], tr['t'] = cx, cy, t
            tr['n'] += 1
            # velocity = slope of a straight line through the last TRACK_WINDOW s. The
            # centre of the visible points jumps when another side of a box comes into
            # view; over a window that jump is small, while a real move keeps adding up.
            h = tr['hist']
            h.append((t, cx, cy))
            while h and t - h[0][0] > TRACK_WINDOW:
                h.pop(0)
            if h[-1][0] - h[0][0] >= TRACK_MIN_SPAN:
                ht = np.array([q[0] for q in h]) - t
                hx = np.array([q[1] for q in h])
                hy = np.array([q[2] for q in h])
                tc = ht - ht.mean()
                den = float((tc * tc).sum())
                tr['vx'] = float((tc * (hx - hx.mean())).sum() / den)
                tr['vy'] = float((tc * (hy - hy.mean())).sum() / den)
            sp = math.hypot(tr['vx'], tr['vy'])
            hl = tr.setdefault('hl', [])
            hl.append((t, cx, cy, tw))
            tr['tw'] = tw
            while hl and t - hl[0][0] > SLOW_WINDOW:
                hl.pop(0)
            span = hl[-1][0] - hl[0][0]
            net = math.hypot(hl[-1][1] - hl[0][1], hl[-1][2] - hl[0][2])
            slow = span >= 1.5 and net >= SLOW_NET and sp > SLOW_SPEED
            if tr['n'] >= MOVING_MIN_N and (sp > MOVING_SPEED or slow):
                tr['mt'] = t                            # lane direction and top speed
                # top speed: 80th percentile of the last 3 s (one noisy reading from a
                # partly hidden can must not set it, or a steady can looks like slowing)
                sph = tr.setdefault('sph', [])
                sph.append((t, sp))
                while sph and t - sph[0][0] > MOVING_MEMORY:
                    sph.pop(0)
                v = [q[1] for q in sph]
                tr['smax'] = float(np.percentile(v, 80)) if len(v) >= 3 else max(tr['smax'], sp)
                tr['ux'], tr['uy'] = tr['vx'] / sp, tr['vy'] / sp
            if self.is_moving(tr, t):
                moving_mask[gs[best]] = True
                self.feed(tr, t, wids[best], tw)
        for j, (cx, cy) in enumerate(cents):
            if j not in used:
                self.tracks.append({'x': cx, 'y': cy, 'vx': 0.0, 'vy': 0.0, 't': t, 'n': 1,
                                    'id': self.next_id, 'smax': 0.0, 'ux': 1.0, 'uy': 0.0,
                                    'mt': -1e9, 'hist': [(t, cx, cy)]})
                self.next_id += 1
        # a track no longer seen is dropped (its can's pattern stays)
        for tr in self.tracks:
            if t - tr['t'] >= TRACK_FORGET and tr.get('pid') is not None:
                p = self.pattern(tr['pid'])
                if p is not None and p['tid'] == tr['id']:
                    p['lost'] = (tr['t'], tr['x'], tr['y'], p['dir'], tr.get('tw', tr['t']))
                    p['tid'] = None
        self.patterns = [p for p in self.patterns if t - p['seen'] < PAT_FORGET]
        self.tracks = [tr for tr in self.tracks if t - tr['t'] < TRACK_FORGET]
        return moving_mask

    # ------------------------------------------------ learned motion patterns
    # Each moving can gets a pattern that outlives its track (the can leaves the LiDAR's
    # view and comes back as a new track). A lane is a straight axis with two turning
    # ends; a circle is a centre, a radius and a turn rate. With the pattern the can's
    # position can be predicted for a whole crossing, not only for the next 3 s.
    def pattern(self, pid):
        for p in self.patterns:
            if p['id'] == pid:
                return p
        return None

    @staticmethod
    def lane_s(p, x, y):
        """Position along a lane's axis, and distance across it."""
        dx, dy = x - p['o'][0], y - p['o'][1]
        return dx * p['u'][0] + dy * p['u'][1], -dx * p['u'][1] + dy * p['u'][0]

    def lane_ends(self, p):
        """(low end, high end) along the axis from the turning points seen, None if not
        seen yet; and the extent seen so far."""
        def ends(sign):
            # turning points seen; one worked out from time out of view only when that end
            # was never seen (a long time away can hide more than one trip)
            seen = [q for q in p['revs'] if q[3] * sign > 0 and not q[4]]
            return [self.lane_s(p, q[1], q[2])[0]
                    for q in (seen or [q for q in p['revs'] if q[3] * sign > 0])][-6:]
        lo, hi = ends(-1), ends(1)
        s = [self.lane_s(p, q[1], q[2])[0] for q in p['pts']] + lo + hi
        # the furthest turning point seen (5 Hz scans only ever read an end short), and never
        # short of a place the can was seen at (a can half hidden can look like it turned)
        return (min(lo + s) if lo else None, max(hi + s) if hi else None, min(s), max(s))

    def find_pattern(self, x, y):
        best, bd = None, PAT_JOIN
        for p in self.patterns:
            if p['tid'] is not None or p['kind'] is None:
                continue
            if p['kind'] == 'lane':
                s, d = self.lane_s(p, x, y)
                lo, hi, smin, smax = self.lane_ends(p)
                lo = smin - 1.5 if lo is None else lo - 0.3
                hi = smax + 1.5 if hi is None else hi + 0.3
                d = abs(d) if lo <= s <= hi else float('inf')
            else:
                d = abs(math.hypot(x - p['c'][0], y - p['c'][1]) - p['R'])
            if d < bd:
                best, bd = p, d
        return best

    def feed(self, tr, t, wid, tw=None):
        """Add the newest position of a moving track to its can's pattern."""
        p = self.pattern(tr.get('pid'))
        if p is None:
            p = self.find_pattern(tr['x'], tr['y'])
            if p is None:
                p = {'id': self.next_pid, 'kind': None, 'pts': [], 'revs': [], 'dir': 0,
                     'last': None, 'lost': None, 'tid': None, 'seen': t, 'r': 0.0, 'wids': [],
                     'v': 0.0, 'o': (tr['x'], tr['y']), 'u': (1.0, 0.0),
                     'learned': False, 'c': (0.0, 0.0), 'R': 0.0, 'w': 0.0}
                self.next_pid += 1
                self.patterns.append(p)
            elif p['lost'] is not None and p['kind'] == 'lane':
                self.infer_reversal(p, tr, t, t if tw is None else tw)
            p['lost'] = None
            tr['pid'] = p['id']
        p['tid'], p['seen'] = tr['id'], t
        tw = t if tw is None else tw
        p['pts'].append((t, tr['x'], tr['y'], tw))
        p['now'] = (t, tr['x'], tr['y'], tr['vx'], tr['vy'], tw)     # newest sighting
        while p['pts'] and t - p['pts'][0][0] > PAT_KEEP:
            p['pts'].pop(0)
        # size: the widest view of the can (the visible arc is close to its diameter)
        p['wids'] = (p['wids'] + [wid])[-50:]
        p['r'] = max(CAN_R_MIN, min(0.60, float(np.percentile(p['wids'], 90)) / 2.0 + 0.03))
        p['vs'] = (p.get('vs', []) + [tr['smax']])[-50:]
        self.feed_clock(p, tr, t)
        kind, fit = self.classify(p)
        if kind == 'circle' and fit is not None:      # no fit: too few or too short positions
            self.feed_circle(p, tr, t, fit)
        elif kind == 'lane':
            self.feed_lane(p, tr, t)

    def feed_clock(self, p, tr, t):
        """Speed of the can in sim time and in wall time, from straight runs only (no turn
        round inside the run). A can moved by a script on the wall clock (the course
        dynamic_obstacles.py) has a steady wall speed while its sim speed follows the real
        time factor; a can moved in sim time is the other way round. The steadier clock
        is used to predict it."""
        hl = tr.get('hl', [])
        if len(hl) >= 6 and hl[-1][0] - hl[0][0] >= 1.5 and t - p.get('spd_t', -1e9) > 0.5:
            xy = np.array([[q[1], q[2]] for q in hl])
            path = float(np.hypot(*np.diff(xy, axis=0).T).sum())
            net = float(np.hypot(*(xy[-1] - xy[0])))
            dts, dtw = hl[-1][0] - hl[0][0], hl[-1][3] - hl[0][3]
            if net > 0.25 and net >= 0.9 * path and dtw > 1e-3:
                p['spd_t'] = t
                p['spd'] = (p.get('spd', []) + [(net / dts, net / dtw)])[-40:]
        sp = np.array(p.get('spd', []))
        clock = p.get('clock', 'sim')
        if len(sp) >= CLOCK_SAMPLES:
            cv = sp.std(axis=0) / np.maximum(sp.mean(axis=0), 1e-6)
            new = 'wall' if cv[1] < CLOCK_RATIO * cv[0] else \
                ('sim' if cv[0] < CLOCK_RATIO * cv[1] else clock)
            if new != clock:
                self.log.append('Can %d keeps time with the %s clock (speed spread %.0f%% in sim '
                                'time, %.0f%% in wall time).' % (p['id'], new, 100 * cv[0], 100 * cv[1]))
                clock = new
        p['clock'] = clock
        if len(sp):
            p['v_sim'] = float(np.median(sp[:, 0]))
            p['v'] = float(np.median(sp[:, 1 if clock == 'wall' else 0]))
        else:
            p['v_sim'] = p['v'] = float(np.median(p['vs']))

    def ptime(self, p, t, tw):
        """A time in the can's own clock."""
        return tw if p.get('clock') == 'wall' else t

    def feed_lane(self, p, tr, t):
        pts = np.array([[q[1], q[2]] for q in p['pts']])
        if len(pts) < 5:
            return
        m = pts.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov((pts - m).T))
        u = evec[:, 1]
        if p['kind'] == 'lane' and u[0] * p['u'][0] + u[1] * p['u'][1] < 0:
            u = -u                                   # keep the axis direction stable
        q = pts - m
        s = q @ u
        lat = q @ np.array([-u[1], u[0]])
        if s.max() - s.min() < LANE_MIN_SPAN or math.sqrt(float((lat ** 2).mean())) > LANE_RMS:
            return
        was = p['kind']
        if was == 'circle':                          # it was not a circle after all: start again
            p.update(last=None, dir=0, revs=[], learned=False)
        p['kind'], p['o'], p['u'] = 'lane', (float(m[0]), float(m[1])), (float(u[0]), float(u[1]))
        vs = tr['vx'] * u[0] + tr['vy'] * u[1]
        if abs(vs) < 0.6 * p['v_sim']:
            return                                   # slowing at an end: direction unclear
        d = 1 if vs > 0 else -1
        pend = p.get('pend')
        if pend is not None:
            # a turning point counts once the same track is seen going away from it for
            # TURN_CONFIRM m; a can going out of view behind a door post can look like it
            # turned, but then the track is lost first
            q, qd, tid = pend
            if tr['id'] != tid or d == qd:
                p['pend'] = None
            elif abs(self.lane_s(p, tr['x'], tr['y'])[0] - self.lane_s(p, q[1], q[2])[0]) > TURN_CONFIRM:
                p['revs'] = (p['revs'] + [(q[0], q[1], q[2], qd, False)])[-10:]
                p['pend'] = None
                self.check_learned(p, t)
        if p['dir'] and d != p['dir'] and was == 'lane':
            # turned round: the turning point is the furthest point of the last few seconds
            rec = [q_ for q_ in p['pts'] if t - q_[0] < 4.0]
            ss = [self.lane_s(p, q_[1], q_[2])[0] for q_ in rec]
            k = int(np.argmax(ss)) if p['dir'] > 0 else int(np.argmin(ss))
            p['pend'] = (rec[k], p['dir'], tr['id'])
        p['dir'] = d
        p['last'] = (t, tr['x'], tr['y'], d, tr.get('tw', t))

    def infer_reversal(self, p, tr, t, tw):
        """The can left the view going one way and came back the other way: it turned
        round out of view. Equal time out and back gives where (the far end)."""
        lt, lx, ly, ld, ltw = p['lost']
        u = p['u']
        vs = tr['vx'] * u[0] + tr['vy'] * u[1]
        if not ld or abs(vs) < 0.6 * p['v_sim'] or (1 if vs > 0 else -1) != -ld or t - lt > 30.0:
            return
        s_exit = self.lane_s(p, lx, ly)[0]
        s_enter = self.lane_s(p, tr['x'], tr['y'])[0]
        gap = self.ptime(p, t, tw) - self.ptime(p, lt, ltw)     # time away, in the can's clock
        s_far = (s_exit + s_enter + ld * p['v'] * gap) / 2.0
        if (ld > 0 and s_far < max(s_exit, s_enter) - 0.2) or \
                (ld < 0 and s_far > min(s_exit, s_enter) + 0.2):
            return
        if p['learned']:
            # refine a known end only: a long time away can hide more than one trip
            lo, hi, _, _ = self.lane_ends(p)
            end = hi if ld > 0 else lo
            if end is None or abs(s_far - end) > 1.0:
                return
        xf, yf = p['o'][0] + s_far * u[0], p['o'][1] + s_far * u[1]
        p['revs'] = (p['revs'] + [(lt, xf, yf, ld, True)])[-10:]
        self.log.append('Can %d turned round out of view: far end of its lane worked out at '
                        '(%.2f, %.2f).' % (p['id'], xf, yf))
        p['dir'] = -ld
        self.check_learned(p, t)

    def check_learned(self, p, t):
        if p['learned'] or p['kind'] != 'lane':
            return
        lo, hi, _, _ = self.lane_ends(p)
        if lo is not None and hi is not None and hi - lo > 0.3:
            p['learned'] = True
            a = (p['o'][0] + lo * p['u'][0], p['o'][1] + lo * p['u'][1])
            b = (p['o'][0] + hi * p['u'][0], p['o'][1] + hi * p['u'][1])
            self.log.append('Learned can %d: lane (%.2f, %.2f) to (%.2f, %.2f), %.2f m/s, period '
                            '%.1f s (%s clock), size %.2f m.'
                            % (p['id'], a[0], a[1], b[0], b[1], p['v'], 2 * (hi - lo) / max(p['v'], 0.05),
                               p.get('clock', 'sim'), p['r']))

    @staticmethod
    def classify(p):
        """Line or circle through the can's positions: ('lane' | 'circle' | None, circle fit).
        A circle is fitted to all positions (least squares), so walls hiding part of it
        do not matter; a lane is a line with a small spread across it."""
        if len(p['pts']) < 8:
            return p['kind'], None
        P = np.array([[q[1], q[2]] for q in p['pts']])
        m = P.mean(axis=0)
        Q = P - m
        ev, evec = np.linalg.eigh(np.cov(Q.T))
        lane_rms = math.sqrt(max(float(ev[0]), 0.0))
        if float(np.ptp(Q @ evec[:, 1])) < LANE_MIN_SPAN:
            return p['kind'], None
        A = np.column_stack((Q[:, 0], Q[:, 1], np.ones(len(Q))))
        sol = np.linalg.lstsq(A, -(Q ** 2).sum(axis=1), rcond=None)[0]
        cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
        R2 = cx * cx + cy * cy - sol[2]
        fit = None
        if R2 > 0:
            R = math.sqrt(R2)
            res = float(np.sqrt(((np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - R) ** 2).mean()))
            fit = (float(cx + m[0]), float(cy + m[1]), R, res)
            if R < CIRCLE_R_MAX and res < CIRCLE_RES and res < 0.5 * lane_rms:
                return 'circle', fit
        if lane_rms < LANE_RMS:
            return 'lane', fit
        return None, fit

    def feed_circle(self, p, tr, t, fit):
        if p['kind'] == 'lane':                      # not a lane after all: start again
            p.update(last=None, learned=False)
        p['kind'] = 'circle'
        cx, cy, R, res = fit
        p['c'], p['R'] = (cx, cy), R
        # turning direction from the can's velocity about the centre
        z = (tr['x'] - cx) * tr['vy'] - (tr['y'] - cy) * tr['vx']
        p['w'] = math.copysign(p['v'] / max(R, 0.1), z)
        p['last'] = (t, math.atan2(tr['y'] - cy, tr['x'] - cx), tr.get('tw', t))
        ang = np.degrees(np.arctan2([q[2] - cy for q in p['pts']], [q[1] - cx for q in p['pts']]))
        cover = 10 * len(set((ang // 10).astype(int).tolist()))
        if not p['learned'] and cover >= CIRCLE_COVER and len(p['pts']) >= 15:
            p['learned'] = True
            self.log.append('Learned can %d: circle centre (%.2f, %.2f), radius %.2f m, %.2f rad/s, '
                            'size %.2f m.' % (p['id'], p['c'][0], p['c'][1], p['R'], p['w'], p['r']))

    @staticmethod
    def is_moving(tr, t):
        return tr['smax'] > SLOW_SPEED and t - tr['mt'] < MOVING_MEMORY

def pat_predict(m, ts):
    """Positions (map) of a learned can m at the absolute times ts (array)."""
    if m['kind'] == 'lane':
        (ax, ay), (bx, by), L, v = m['a'], m['b'], m['L'], m['v']
        t0, s0, d = m['last']
        s0 = min(max(s0, 0.0), L)
        q = np.mod((s0 if d > 0 else 2 * L - s0) + v * (ts - t0), 2 * L)
        f = np.where(q < L, q, 2 * L - q) / L
        return ax + f * (bx - ax), ay + f * (by - ay)
    th = m['th0'] + m['w'] * (ts - m['t0'])
    return m['c'][0] + m['R'] * np.cos(th), m['c'][1] + m['R'] * np.sin(th)


def pat_at(m, dts):
    """Positions of a learned can dts seconds of sim time from now. A can that keeps
    wall clock time is moved on by dts / RTF of its own clock."""
    return pat_predict(m, m['now'] + np.asarray(dts, dtype=float) * m['scale'])


def band_dist(m, xs, ys):
    """Distance from points to the line or circle a can sweeps (its centre's path)."""
    if m['kind'] == 'lane':
        (ax, ay), (bx, by) = m.get('ba', m['a']), m.get('bb', m['b'])
        dx, dy = bx - ax, by - ay
        f = np.clip(((xs - ax) * dx + (ys - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        return np.hypot(xs - ax - f * dx, ys - ay - f * dy)
    return np.abs(np.hypot(xs - m['c'][0], ys - m['c'][1]) - m['R'])


def path_stretch(pts, cum, models, look=CROSS_LOOK):
    """The first stretch of the path (pts[0] = robot) where the robot can not stand while the
    can passes (closer to its line than wclr). Returns (s_wait, s_exit, cans involved) along
    the path, or None. Points out of it are places to wait, even inside the timed clearance."""
    xs, ys = pts[:, 0], pts[:, 1]
    near = [band_dist(m, xs, ys) < m['wclr'] + WAIT_EXTRA for m in models]
    for n, m in zip(near, models):   # the robot itself is in only when it is closer than wclr
        n[0] = band_dist(m, xs[:1], ys[:1])[0] < m['wclr']
    inside = np.any(near, axis=0)
    idx = np.nonzero(inside & (cum <= look))[0]
    if idx.size == 0:
        return None
    i0 = int(idx[0])
    i1 = i0
    while i1 < len(pts) and (inside[i1] or np.any(inside[i1:] & (cum[i1:] < cum[i1] + 0.5))):
        i1 += 1                       # leaving and coming back within 0.5 m counts as one stretch
    s_exit = float(cum[min(i1, len(pts) - 1)]) + 0.10
    inv = [m for m, n in zip(models, near) if n[i0:i1 + 1].any()]
    return max(0.0, float(cum[i0]) - 0.05), s_exit, inv


def cross_margins(pts, cum, s_exit, models, now, taus, v, delay, dt=CROSS_DT):
    """For each start time tau: the smallest (distance - clearance) between the robot and the
    learned cans, the robot waiting at pts[0] until tau + delay and then driving the path at
    v until s_exit. A crossing is safe when this is >= 0."""
    taus = np.asarray(taus, dtype=float)
    ts = np.arange(0.0, taus[-1] + delay + s_exit / v + dt, dt)
    S = v * np.clip(ts[None, :] - taus[:, None] - delay, 0.0, None)
    live = S < s_exit
    Sf = np.minimum(S, s_exit)
    rx = np.interp(Sf, cum, pts[:, 0])
    ry = np.interp(Sf, cum, pts[:, 1])
    out = np.full(len(taus), np.inf)
    for m in models:
        cx, cy = pat_at(m, ts)
        d = np.hypot(rx - cx[None, :], ry - cy[None, :]) - m['clr']
        d[band_dist(m, rx, ry) >= m['wclr']] = np.inf   # far enough from the line whenever
        d[~live] = np.inf
        out = np.minimum(out, d.min(axis=1))
    return out


def traj_margin(xs, ys, ts, models, now):
    """Smallest (distance - clearance) to the learned cans along a robot trajectory."""
    best = np.inf
    for m in models:
        cx, cy = pat_at(m, ts)
        d = np.hypot(xs - cx, ys - cy) - m['clr']
        d[band_dist(m, xs, ys) >= m['wclr']] = np.inf
        best = min(best, float(d.min()))
    return best


class RRTStar:
    """RRT* (Karaman and Frazzoli 2011) on the planner's blocked grid, in a local box.

    Each sample: find the nearest node, steer at most RRT_STEP towards the sample,
    then (the "star" part) pick as parent the neighbour within radius r that gives
    the lowest cost from the start, and rewire neighbours through the new node when
    that makes them cheaper. Edges are collision checked on the inflated grid."""

    def __init__(self, planner, rng=None):
        self.P = planner
        self.rng = rng if rng is not None else np.random.default_rng()

    def free(self, x, y):
        r, c = self.P.to_cell(x, y)
        return self.P.inside(r, c) and not self.P.blocked[r, c]

    def edge_free(self, a, b, step=None):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(d / (step or 0.5 * self.P.res)))
        for k in range(1, n + 1):
            t = k / n
            if not self.free(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])):
                return False
        return True

    def plan(self, start, goal):
        """Returns (path [(x, y), ...] from start to goal, nodes, edges) or (None, nodes, edges)."""
        x0 = min(start[0], goal[0]) - RRT_PAD
        x1 = max(start[0], goal[0]) + RRT_PAD
        y0 = min(start[1], goal[1]) - RRT_PAD
        y1 = max(start[1], goal[1]) + RRT_PAD
        nodes = [tuple(start)]
        parent = [-1]
        self.first_cost = None
        cost = [0.0]
        goal_node, first_sol, t_first = None, None, None
        t_start = time.time()
        for it in range(RRT_ITERS):
            if first_sol is not None and it - first_sol > RRT_AFTER_FIRST:
                break
            if it % 50 == 0:
                t = time.time()
                if t_first is not None and t - t_first > RRT_TIME_AFTER_FIRST:
                    break
                if t_first is None and t - t_start > RRT_TIME_MAX:
                    break
            if self.rng.random() < RRT_GOAL_BIAS:
                q = goal
            else:
                q = (self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
            arr = np.asarray(nodes)
            d2 = (arr[:, 0] - q[0]) ** 2 + (arr[:, 1] - q[1]) ** 2
            i_near = int(np.argmin(d2))
            near = nodes[i_near]
            dist = math.sqrt(float(d2[i_near]))
            if dist < 1e-6:
                continue
            k = min(1.0, RRT_STEP / dist)
            new = (near[0] + k * (q[0] - near[0]), near[1] + k * (q[1] - near[1]))
            if not self.free(*new):
                continue
            n = len(nodes)
            radius = min(RRT_R_MAX, RRT_GAMMA * math.sqrt(math.log(n + 1) / (n + 1)))
            radius = max(radius, RRT_STEP)
            dn = np.sqrt((arr[:, 0] - new[0]) ** 2 + (arr[:, 1] - new[1]) ** 2)
            neigh = np.nonzero(dn <= radius)[0]
            # choose the parent that gives the cheapest path from the start
            best_p, best_c = None, float('inf')
            for j in neigh[np.argsort(np.asarray(cost)[neigh] + dn[neigh])]:
                c = cost[j] + dn[j]
                if c < best_c and self.edge_free(nodes[j], new):
                    best_p, best_c = int(j), c
                    break                          # sorted by c: the first free one is best
            if best_p is None:
                continue
            nodes.append(new)
            parent.append(best_p)
            cost.append(best_c)
            i_new = len(nodes) - 1
            # rewire: neighbours that get cheaper through the new node switch parent
            for j in neigh:
                j = int(j)
                if j == best_p:
                    continue
                c = best_c + dn[j]
                if c + 1e-9 < cost[j] and self.edge_free(new, nodes[j]):
                    delta = cost[j] - c
                    parent[j] = i_new
                    cost[j] = c
                    self.push_cost(j, delta, parent, cost)
            # connect to the goal
            dg = math.hypot(goal[0] - new[0], goal[1] - new[1])
            if dg <= RRT_STEP and self.edge_free(new, goal):
                if goal_node is None:
                    nodes.append(tuple(goal))
                    parent.append(i_new)
                    cost.append(best_c + dg)
                    goal_node = len(nodes) - 1
                    first_sol = it
                    t_first = time.time()
                    self.first_cost = best_c + dg
                elif best_c + dg < cost[goal_node]:
                    parent[goal_node] = i_new
                    cost[goal_node] = best_c + dg
        edges = [(nodes[parent[i]], nodes[i]) for i in range(1, len(nodes))]
        if goal_node is None:
            return None, nodes, edges
        path, i = [], goal_node
        while i != -1:
            path.append(nodes[i])
            i = parent[i]
        return path[::-1], nodes, edges

    def smooth(self, path):
        """Shortcut smoothing: from each waypoint jump to the furthest later one in free line
        of sight (same collision check as the tree edges). Never longer than the input."""
        out, i = [path[0]], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.edge_free(path[i], path[j], 0.2 * self.P.res):
                j -= 1
            out.append(path[j])
            i = j
        return out

    @staticmethod
    def push_cost(root, delta, parent, cost):
        """After a rewire, every node below `root` gets cheaper by the same amount."""
        children = {}
        for i, p in enumerate(parent):
            if p >= 0:
                children.setdefault(p, []).append(i)
        stack = list(children.get(root, []))
        while stack:
            i = stack.pop()
            cost[i] -= delta
            stack.extend(children.get(i, []))

def path_length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))

def densify(pts, step):
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return out


class Task2(Node):
    """Environment localization and navigation task."""

    def __init__(self):
        super().__init__('task2_node')
        occ, free, res, ox, oy = load_map(MAP_NAME)
        self.planner = Planner(occ, free, res, ox, oy)
        self.get_logger().info('Loaded map "%s": %d x %d cells, %.2f m/cell'
                               % (MAP_NAME, occ.shape[1], occ.shape[0], res))

        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.goal_cb, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl_cb, 10)
        self.loc_std = float('inf')     # AMCL position standard deviation (m)
        self.front_xy = (np.zeros(0), np.zeros(0))
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.local_pub = self.create_publisher(Path, '/local_plan', 10)
        self.tree_pub = self.create_publisher(Marker, '/rrt_tree', 10)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        try:
            m_occ, m_free, m_res, m_ox, m_oy = load_map(RELOC_MAP_NAME)
        except Exception:
            m_occ, m_free, m_res, m_ox, m_oy = occ, free, res, ox, oy
        self.matcher = ScanMatcher(m_occ, m_res, m_ox, m_oy, m_free)
        self.last_scan = None            # (stamp msg, ranges, angles) of the newest scan
        self.map_odom = None             # last map -> odom while AMCL was sure
        self.lost_since = None
        self.last_reloc_t = -1e9
        self.resume_state = 'PLAN'
        self.fit = 1.0                   # share of the newest scan's beams on mapped walls
        self.fit_low_since = None
        self.tracker = MovingTracker()
        self.clear_since = None
        self.lost_note_t = -1e9

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goals = []                  # queue of (x, y, yaw)
        self.goal = None
        self.path = []
        self.path_idx = 0
        # IDLE, PLAN, WAIT, FOLLOW, YIELD, ALIGN, BACKUP, RELOC,
        # HOLD (wait spot outside a moving can's area), CROSS, BACKOUT, TILT
        self.state = 'IDLE'
        self.state_t = 0.0
        self.goal_t0 = 0.0
        self.need_replan = False
        self.front_min = float('inf')
        self.rear_min = float('inf')
        self.scan_angles = None
        self.blocked_since = None
        self.progress_pose, self.progress_t = None, 0.0
        self.fails = 0
        self.cleared_all = False
        self.last_replan_t = -1e9
        self.old_path, self.old_idx = [], 0

        self._wall = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.init_cross_state()
        self.rrt = RRTStar(self.planner)
        self.rrt_count = 0
        self.create_subscription(Imu, '/imu', self.imu_cb, 10)
        self.timer = self.create_timer(0.1, self.timer_cb)
        self.get_logger().info('Task 2 navigator ready. Waiting for goals.')

    def init_cross_state(self):
        """State of the timed crossing of learned cans and of the IMU checks."""
        self.cross_t = -1e9              # last crossing check while waiting
        self.cross_note = ''             # last waiting message (printed when it changes)
        self.cross_in = False
        self.hold_learned_t = None
        self.hold_gap = CROSS_CHECK_GAP
        self.detour_tried = set()        # cans a way round was already looked for (this goal)
        self.cross_dist, self.cross_prev = 0.0, None
        self.cross_speeds = []           # measured average speed of past crossings (m/s)
        self.rtf = 1.0                   # real time factor (sim s per wall s), measured
        self.rtf_hist = []
        self.tilt = 0.0                  # rad, from /imu (0 if there is no IMU)
        self.tilt_since = None
        self.level_since = None
        self.tilt_pose = None
        self.tilt_backed = False
        self.resume_tilt = 'IDLE'
        self.last_jolt_t = -1e9

    # ------------------------------------------------------------ callbacks
    def goal_cb(self, msg):
        q = msg.pose.orientation
        g = (msg.pose.position.x, msg.pose.position.y, yaw_from_quat(q))
        self.goals.append(g)
        self.get_logger().info('Goal received (%.2f, %.2f, %.0f deg), %d in queue'
                               % (g[0], g[1], math.degrees(g[2]), len(self.goals)))

    def wall_now(self):
        if getattr(self, '_wall', None) is None:
            return self.now()
        return self._wall.now().nanoseconds * 1e-9

    def update_rtf(self, now):
        """Sim seconds per wall second over the last 5 s (cans may run on the wall clock)."""
        w = self.wall_now()
        h = self.rtf_hist
        h.append((now, w))
        while len(h) > 2 and h[-1][1] - h[0][1] > 5.0:
            h.pop(0)
        if h[-1][1] - h[0][1] > 0.5:
            self.rtf = min(3.0, max(0.05, (h[-1][0] - h[0][0]) / (h[-1][1] - h[0][1])))

    def imu_cb(self, msg):
        q = msg.orientation
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        self.tilt = max(abs(roll), abs(pitch))
        a = msg.linear_acceleration
        acc = math.hypot(a.x, a.y)
        now = self.now()
        if acc > SHOVE_ACC and now - self.last_jolt_t > 1.0:
            # shoved: the odom frame no longer matches the world, so every static thing
            # would look like it moved. Start the tracks again (patterns are kept).
            self.last_jolt_t = now
            self.tracker.tracks = []
            self.get_logger().warn('Shoved (IMU %.1f m/s^2): moving can tracks reset.' % acc)

    def amcl_cb(self, msg):
        c = msg.pose.covariance
        self.loc_std = math.sqrt(max(c[0], c[7], 0.0))

    def scan_cb(self, msg):
        n = len(msg.ranges)
        if self.scan_angles is None or len(self.scan_angles) != n:
            a = msg.angle_min + np.arange(n) * msg.angle_increment
            self.scan_angles = np.arctan2(np.sin(a), np.cos(a))
        r = np.asarray(msg.ranges, dtype=np.float32)
        valid = np.isfinite(r) & (r > msg.range_min)
        rr = np.where(valid, r, msg.range_max)
        a = self.scan_angles
        good = valid & (r < msg.range_max - 0.05)
        self.last_scan = (msg.header, r[good].astype(np.float64), a[good].astype(np.float64))
        self.front_min = float(rr[np.abs(a) < FRONT_HALF_ANGLE].min())
        self.rear_min = float(rr[np.abs(a) > math.pi - math.radians(35)].min())
        if self.tilt > TILT_MAX:
            return          # a tilted LiDAR sees the floor: no tracking, no obstacles

        # obstacle layer: hits within OBST_RANGE, transformed into the map frame.
        # Skipped while AMCL is unsure: with a wrong pose, real walls would be added
        # as fake obstacles in open space and could close off doorways.
        try:
            t = self.tf_buffer.lookup_transform('map', msg.header.frame_id, Time(),
                                                timeout=Duration(seconds=0.0))
        except Exception:
            return
        tx, ty = t.transform.translation.x, t.transform.translation.y
        yaw = yaw_from_quat(t.transform.rotation)

        # how well the scan fits the map here; new (unmapped) hits are tracked in odom
        ex, ey = tx + r * np.cos(a + yaw), ty + r * np.sin(a + yaw)
        dmap = np.where(valid, self.matcher.sample(np.where(valid, ex, 0.0),
                                                   np.where(valid, ey, 0.0))[0], 0.0)
        hit = valid & (r < msg.range_max - 0.05)
        if hit.sum() >= 10:
            self.fit = float((dmap[hit] < RELOC_HIT).mean())
        moving_beam = np.zeros(len(r), dtype=bool)
        new = hit & (dmap > NEW_OBST_GAP) & (r < TRACK_RANGE)
        odo = self.lookup('odom', msg.header.frame_id)
        if odo is not None and self.fit >= FIT_LOST:
            ox_, oy_, oyaw = odo
            idx = np.nonzero(new)[0]
            mm = self.tracker.update(ox_ + r[idx] * np.cos(a[idx] + oyaw),
                                     oy_ + r[idx] * np.sin(a[idx] + oyaw), self.now(), ox_, oy_,
                                     self.wall_now())
            moving_beam[idx[mm]] = True

        # whatever is right in front, kept for when the robot gets blocked
        front = valid & (r < FORCE_RANGE) & (np.abs(a) < math.radians(50))
        self.front_xy = (tx + r[front] * np.cos(a[front] + yaw),
                         ty + r[front] * np.sin(a[front] + yaw))

        if self.loc_std > LOC_STD_MAX:
            return
        use = valid & (r < OBST_RANGE) & ~moving_beam   # moving cans leave no trail
        ang = a[use] + yaw
        xs = tx + r[use] * np.cos(ang)
        ys = ty + r[use] * np.sin(ang)
        changed = self.planner.add_scan(xs, ys, self.now())
        # free space seen again: beams with no hit clear all the way to OBST_RANGE
        cleared = self.planner.clear_rays(tx, ty, a + yaw, np.where(valid, r, OBST_RANGE + CLEAR_MARGIN))
        if changed and self.state == 'FOLLOW':
            self.need_replan = True
        elif cleared and self.state == 'YIELD':
            self.need_replan = True

    # ------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        return self.lookup('map', 'base_footprint')

    def lookup(self, target, source, stamp=None):
        """(x, y, yaw) of `source` in `target`. A map pose is the LATEST map -> odom from AMCL
        combined with odometry at `stamp`: AMCL publishes map -> odom only about 1 to 2 times
        a second on a loaded machine (Piazza @57), and a direct map lookup then returns a pose
        up to seconds old. Odometry is never stale."""
        if target == 'map' and source != 'odom':
            mo, ob = self.tf_xyz('map', 'odom'), self.tf_xyz('odom', source, stamp)
            if mo is not None and ob is not None:
                c, s_ = math.cos(mo[2]), math.sin(mo[2])
                return mo[0] + c * ob[0] - s_ * ob[1], mo[1] + s_ * ob[0] + c * ob[1], mo[2] + ob[2]
        return self.tf_xyz(target, source, stamp)

    def tf_xyz(self, target, source, stamp=None):
        try:
            when = Time.from_msg(stamp) if stamp is not None else Time()
            t = self.tf_buffer.lookup_transform(target, source, when, timeout=Duration(seconds=0.0))
        except Exception:
            try:
                t = self.tf_buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0.0))
            except Exception:
                return None
        p = t.transform.translation
        return p.x, p.y, yaw_from_quat(t.transform.rotation)

    def fit_lost(self, now):
        """True once the scan has fitted the map badly for FIT_LOST_TIME: the pose is wrong,
        whatever AMCL's std says (AMCL does not notice a robot thrown by a can at once)."""
        if not math.isfinite(self.loc_std) or self.fit >= FIT_LOST:
            self.fit_low_since = None
            return False
        if self.fit_low_since is None:
            self.fit_low_since = now
        return now - self.fit_low_since > FIT_LOST_TIME

    def track_localization(self, now):
        """Remember map -> odom while AMCL is sure; report True once AMCL looks lost."""
        if not math.isfinite(self.loc_std):
            return False                     # no /amcl_pose yet: nothing to judge
        if self.loc_std < GOOD_STD and self.fit > 0.35:
            mo = self.lookup('map', 'odom')
            if mo is not None:
                self.map_odom = mo
        if self.loc_std > LOST_STD:
            if self.lost_since is None:
                self.lost_since = now
            return now - self.lost_since > LOST_TIME
        self.lost_since = None
        return False

    def relocalize(self, now):
        """Match the newest scan against the map around two guesses (AMCL's pose and the
        odometry pose from the last good AMCL fix); if it fits well, reset AMCL there."""
        self.last_reloc_t = now
        if self.last_scan is None:
            return False
        header, r, a = self.last_scan
        lx, ly = r * np.cos(a), r * np.sin(a)
        guesses = []
        amcl = self.lookup('map', header.frame_id, header.stamp)
        if amcl is not None:
            guesses.append(amcl)
        if self.map_odom is not None:
            o = self.lookup('odom', header.frame_id, header.stamp)
            if o is not None:
                mx, my, myaw = self.map_odom
                c, s = math.cos(myaw), math.sin(myaw)
                guesses.append((mx + c * o[0] - s * o[1], my + s * o[0] + c * o[1], myaw + o[2]))
        if not guesses:
            return False
        before = max(self.matcher.share(g[0], g[1], g[2], lx, ly) for g in guesses)
        prior = guesses[-1] if self.map_odom is not None and len(guesses) > 1 else None
        found = self.matcher.search(guesses, lx, ly, prior)
        if found is None or found[3] < RELOC_SURE:
            # not a clear fit near the guesses: the robot may have been thrown further
            t0 = self.now()
            far = self.matcher.search_global(lx, ly, guesses[-1])
            self.get_logger().info('Relocalization: best fit near the guesses %.2f (before %.2f); '
                                   'whole map search: %s in %.2f s.'
                                   % (0.0 if found is None else found[3], before,
                                      'none clear' if far is None else '%.2f at (%.2f, %.2f)'
                                      % (far[3], far[0], far[1]), self.now() - t0))
            # odometry backs up a near fit only when AMCL itself is unsure (it drifted);
            # after a throw, odometry missed the throw too and proves nothing
            near_odo = (found is not None and prior is not None and self.loc_std > LOST_STD and
                        math.hypot(found[0] - prior[0], found[1] - prior[1]) < 1.0)
            if far is not None and far[3] >= GLOBAL_MIN_SHARE and (
                    found is None or far[3] > found[3] + 0.05):
                found = far
            elif not near_odo:
                found = None        # an unsure fit far from odometry: wait for a new view
        if found is None or found[3] < RELOC_MIN_SHARE or found[3] < before + 0.10:
            self.get_logger().warn('Relocalization: no clear fit (best %.2f, before %.2f).'
                                   % (0.0 if found is None else found[3], before))
            return False
        # found = pose of the LiDAR; AMCL wants the base: step back by the LiDAR offset
        off = self.lookup('base_footprint', header.frame_id)
        sx, sy, syaw, share = found
        if off is not None:
            byaw = syaw - off[2]
            bx = sx - (math.cos(byaw) * off[0] - math.sin(byaw) * off[1])
            by = sy - (math.sin(byaw) * off[0] + math.cos(byaw) * off[1])
        else:
            bx, by, byaw = sx, sy, syaw
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(bx), float(by)
        msg.pose.pose.orientation.z = math.sin(byaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(byaw / 2.0)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05 ** 2
        cov[35] = math.radians(3) ** 2
        msg.pose.covariance = cov
        self.init_pub.publish(msg)
        self.get_logger().warn('AMCL lost: relocalized by scan matching to (%.2f, %.2f, %.0f deg), '
                               '%.0f%% of beams on walls (was %.0f%%).'
                               % (bx, by, math.degrees(byaw), 100 * share, 100 * before))
        self.planner.clear_obstacles()      # obstacles added with the wrong pose are junk
        return True

    def reloc_then(self, now, resume):
        """Relocalize; on success pause in RELOC, then go on in `resume`."""
        if not self.relocalize(now):
            return False
        self.resume_state = resume
        self.set_state('RELOC')
        return True

    # ------------------------------------------------ timed crossing of learned cans
    def wall_along(self, x, y, ux, uy, max_d=6.0):
        """Distance from (x, y) along (ux, uy) to the first mapped wall (map frame)."""
        P = self.planner
        for k in range(1, int(max_d / P.res)):
            r, c = P.to_cell(x + k * P.res * ux, y + k * P.res * uy)
            if not P.inside(r, c) or P.occ[r, c]:
                return k * P.res
        return max_d

    def pattern_models(self, now):
        """The cans with a fitted pattern, in the map frame, ready for pat_predict.
        A lane end not seen yet is put at the wall the can would run into (the widest the
        lane can be); such a can is not 'learned' and is only waited for."""
        pats = []
        for p in self.tracker.patterns:
            if p['kind'] is not None and p['last'] is not None:
                pats.append(p)
            elif p['tid'] is not None and 'now' in p and now - p['now'][0] < 1.0:
                # moving, no pattern yet: a lane along its velocity, reaching to the walls
                # both ways (the widest it can be), so the robot never stands in its way
                t, x, y, vx, vy, tw = p['now']
                sp = math.hypot(vx, vy)
                if sp > SLOW_SPEED:
                    pats.append(dict(p, kind='lane', o=(x, y), u=(vx / sp, vy / sp), revs=[],
                                     pts=[(t, x, y, tw)], last=(t, x, y, 1, tw), learned=False,
                                     v=p['v'], clock=p.get('clock', 'sim')))
        if not pats:
            return []
        mo = self.lookup('map', 'odom')
        if mo is None:
            return []
        c, s = math.cos(mo[2]), math.sin(mo[2])

        def tf(x, y):
            return mo[0] + c * x - s * y, mo[1] + s * x + c * y
        out = []
        wall = self.wall_now()
        for p in pats:
            m = {'id': p['id'], 'kind': p['kind'], 'v': p['v'], 'r': p['r'], 'learned': p['learned']}
            wclock = p.get('clock') == 'wall'
            m['now'] = wall if wclock else now                 # now, in the can's clock
            m['scale'] = 1.0 / self.rtf if wclock else 1.0     # its seconds per sim second
            v_sim = p['v'] / m['scale']                        # speed in sim time, right now
            m['v_sim'] = v_sim
            m['clr'] = p['r'] + ROBOT_R + v_sim * REACT_T + CLEAR_EXTRA
            m['wclr'] = min(m['clr'], p['r'] + ROBOT_R + WAIT_GAP)
            if p['kind'] == 'lane':
                lo, hi, smin, smax = self.tracker.lane_ends(p)
                ox_, oy_ = tf(*p['o'])
                ux, uy = c * p['u'][0] - s * p['u'][1], s * p['u'][0] + c * p['u'][1]
                # an end not seen yet is put at the wall the can would run into (the widest the
                # lane can be); an end worked out from time out of view is never past that wall
                lo_w = smin - max(0.0, self.wall_along(ox_ + smin * ux, oy_ + smin * uy, -ux, -uy) - p['r'])
                hi_w = smax + max(0.0, self.wall_along(ox_ + smax * ux, oy_ + smax * uy, ux, uy) - p['r'])
                lo = lo_w if lo is None else max(lo, lo_w)
                hi = hi_w if hi is None else min(hi, hi_w)
                t0, lx, ly, d, tw0 = p['last']
                t0 = tw0 if wclock else t0
                m['a'] = (ox_ + lo * ux, oy_ + lo * uy)
                m['b'] = (ox_ + hi * ux, oy_ + hi * uy)
                m['L'] = max(hi - lo, 0.05)
                m['last'] = (t0, self.tracker.lane_s(p, lx, ly)[0] - lo, d)
                m['period'] = 2 * m['L'] / max(v_sim, 0.05)       # sim seconds
                # the band (where the robot must not stand) reaches past the measured ends:
                # turning points read short (5 Hz scans, ends worked out from timing)
                pad = LANE_END_PAD + v_sim * 0.2
                m['ba'] = (ox_ + (lo - pad) * ux, oy_ + (lo - pad) * uy)
                m['bb'] = (ox_ + (hi + pad) * ux, oy_ + (hi + pad) * uy)
            else:
                m['c'], m['R'], m['w'] = tf(*p['c']), p['R'], p['w']
                m['t0'] = p['last'][2] if wclock else p['last'][0]
                m['th0'] = p['last'][1] + mo[2]
                m['period'] = 2 * math.pi / max(abs(p['w']) / m['scale'], 0.05)
            # a can not seen for a while is dropped: a partial pattern after 8 s (often a
            # fake mover made by a shove), a learned one after 3 periods (30 s at least)
            gone = now - p['seen']
            if not p['learned'] and gone > PAT_PARTIAL_FORGET:
                continue                         # never fitted and gone: likely not a can
            if p['learned'] and gone > max(20.0, 2.0 * m['period']):
                m['learned'] = False             # real can, timing old: wait to see it again
            out.append(m)
        return out

    def cross_stretch(self, pose, models, path=None, idx=None):
        """Path from the robot (about 12 m) as points + distance along it, and the first
        stretch inside a learned can's area: (pts, cum, s_wait, s_exit, cans) or None."""
        path = self.path if path is None else path
        idx = self.path_idx if idx is None else idx
        if not path:
            return None
        pts = [(pose[0], pose[1])]
        dist = 0.0
        for q in path[idx + 1:]:
            dist += math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1])
            pts.append(q)
            if dist > 12.0:
                break
        pts = np.array(pts, dtype=float)
        if len(pts) < 2:
            return None
        cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
        st = path_stretch(pts, cum, models)
        if st is None:
            return None
        return (pts, cum) + st

    def turn_delay(self, pose, pts):
        """Seconds to turn onto the path before driving."""
        k = min(len(pts) - 1, 6)
        err = abs(wrap_angle(math.atan2(pts[k][1] - pts[0][1], pts[k][0] - pts[0][0]) - pose[2]))
        return err / 1.2 if err > ROTATE_IN_PLACE else 0.0

    def go_margins(self, pose, st, now, taus):
        """Margins of crossing after each start time in taus, for a fast robot and a slow one."""
        pts, cum, s_wait, s_exit, inv = st
        hi = cross_margins(pts, cum, s_exit, inv, now, taus, CROSS_V_HI, 0.0)
        # the slow robot: the measured speed of past crossings when there are some
        v_lo = CROSS_V_LO
        if self.cross_speeds:
            v_lo = min(CROSS_V_LO, max(0.10, 0.9 * float(np.median(self.cross_speeds))))
        lo = cross_margins(pts, cum, s_exit, inv, now, taus, v_lo, self.turn_delay(pose, pts) + 0.3)
        return np.minimum(hi, lo)

    def back_margin(self, pose, inv, now):
        """Margin of backing straight away (3 s) and then stopping."""
        ts = np.arange(0.0, 8.0, CROSS_DT)
        b = DODGE_BACK * np.minimum(ts, 3.0)
        return traj_margin(pose[0] - b * math.cos(pose[2]), pose[1] - b * math.sin(pose[2]), ts, inv, now)

    def cross_note_once(self, msg):
        if msg != self.cross_note:
            self.cross_note = msg
            self.get_logger().info(msg)

    def start_cross(self, why, inv, margin):
        self.get_logger().info('Crossing the area of can %s now (%s, margin %+.2f m over clearance '
                               '%s m).' % ('/'.join(str(m['id']) for m in inv), why, margin,
                                           '/'.join('%.2f' % m['clr'] for m in inv)))
        self.cross_note = ''
        self.cross_in = False
        self.cross_t = -1e9
        self.cross_dist, self.cross_prev = 0.0, None
        self.set_state('CROSS')

    def cross_follow(self, pose, now):
        """Called while following. None: no learned can's area ahead. 'done': the state
        changed. A number: the speed cap that stops the robot at the wait spot, which is
        outside the area the can sweeps (never on its line of movement)."""
        models = self.pattern_models(now)
        if not models:
            return None
        st = self.cross_stretch(pose, models)
        if st is None:
            return None
        pts, cum, s_wait, s_exit, inv = st
        learned = all(m['learned'] for m in inv)
        if s_wait <= 0.02:
            self.inside_decide(pose, st, now)
            return 'done'
        if learned and float(self.go_margins(pose, st, now, [0.0])[0]) >= 0.0:
            return None                  # the whole crossing is clear: keep going
        if self.try_detour(pose, inv):
            return 'done'                # a way round the can's area: no timing needed
        if s_wait < 0.08:
            self.drive(0.0, 0.0)
            self.set_state('HOLD')
            self.cross_t = -1e9
            self.hold_learned_t = None
            return 'done'
        return max(0.05, 0.8 * s_wait)

    def try_detour(self, pose, inv):
        """Plan once with the area of each can in `inv` as a wall. A way round that is not
        much longer (DETOUR_RATIO, DETOUR_EXTRA) is taken: no crossing, no timing. The
        course says cans never block every way, so there often is one."""
        key = tuple(sorted((m['id'], m['learned']) for m in inv))
        if key in self.detour_tried:
            return False
        self.detour_tried.add(key)
        P = self.planner
        X, Y = P.grid_xy()
        block = np.zeros((P.h, P.w), bool)
        for m in inv:
            block |= band_dist(m, X, Y) < m['wclr'] + WAIT_EXTRA
        old_path, old_idx, old_block = self.path, self.path_idx, P.trail_block
        old_len = self.remaining(old_path, old_idx)
        P.trail_block = block if old_block is None else (old_block | block)
        if self.plan(pose):
            new_len = self.remaining(self.path, 0)
            if new_len <= min(DETOUR_RATIO * old_len, old_len + DETOUR_EXTRA):
                self.get_logger().info('Going round the area of can %s: %.1f m (was %.1f m).'
                                       % ('/'.join(str(m['id']) for m in inv), new_len, old_len))
                self.set_state('FOLLOW')
                return True
        P.trail_block = old_block
        self.path, self.path_idx = old_path, old_idx
        self.publish_path()
        return False

    def inside_decide(self, pose, st, now):
        """The robot stands where the can passes (it showed up late, its pattern changed, or
        the path changed): finish the crossing or back out, whichever passes further away."""
        inv = st[4]
        go = float(self.go_margins(pose, st, now, [0.0])[0])
        back = self.back_margin(pose, inv, now) if self.rear_min > 0.35 else -np.inf
        if not all(m['learned'] for m in inv) and self.rear_min > 0.35:
            go = -np.inf                         # motion not learned: the margin means nothing
        if go >= 0.0 or go >= back - 0.05:
            self.start_cross('already inside its area', inv, go)
        else:
            self.get_logger().info('Inside the area of can %d with the can coming: backing '
                                   'out (margin %+.2f m, going on %+.2f m).'
                                   % (inv[0]['id'], back, go))
            self.set_state('BACKOUT')

    def hold_step(self, pose, now):
        """Waiting at the wait spot: learn the can's cycle, then start when the whole crossing
        fits between its passes."""
        v, w = self.follow(pose)                           # face the path while waiting
        self.drive(0.0, w if abs(w) > 0.3 else 0.0)
        if now - self.cross_t < self.hold_gap:
            return
        self.cross_t = now
        self.hold_gap = CROSS_CHECK_GAP
        models = self.pattern_models(now)
        st = self.cross_stretch(pose, models) if models else None
        if st is None or st[2] > 0.3:
            self.cross_note = ''
            self.set_state('FOLLOW')                      # the area moved off the path
            return
        pts, cum, s_wait, s_exit, inv = st
        if s_wait <= 0.02:
            self.inside_decide(pose, st, now)
            return
        waited = now - self.state_t
        ids = '/'.join(str(m['id']) for m in inv)
        if not all(m['learned'] for m in inv) and waited < LEARN_MAX:
            self.cross_note_once('Waiting outside the area of can %s (%.1f m of path inside it) '
                                 'to learn its motion.' % (ids, s_exit - s_wait))
            return
        if self.planner.set_band([m for m in models if m['learned']]):
            # learned (or changed): replan with the can's line as extra cost, so the path
            # crosses square on and keeps as far from the line as the walls allow
            old_path, old_idx = self.path, self.path_idx
            if self.plan(pose):
                st2 = self.cross_stretch(pose, models)
                if st2 is None or st2[2] > 0.3:
                    # the new path waits somewhere else (or not at all): drive there
                    self.get_logger().info('Replanned with can %s\'s path as extra cost: new wait '
                                           'spot %.1f m on.' % (ids, -1.0 if st2 is None else st2[2]))
                    self.cross_note = ''
                    self.progress_pose, self.progress_t = pose, now
                    self.set_state('FOLLOW')
                    return
                st = st2
                pts, cum, s_wait, s_exit, inv = st
                self.get_logger().info('Replanned with can %s\'s path as extra cost: %.1f m of '
                                       'path inside its area.' % (ids, s_exit - s_wait))
            else:
                self.path, self.path_idx = old_path, old_idx
        taus = np.arange(0.0, CROSS_SEARCH, CROSS_TAU_STEP)
        mg = self.go_margins(pose, st, now, taus)
        self.hold_gap = 0.0              # learned: check every tick so the moment is not missed
        if mg[0] >= 0.0:
            self.start_cross('safe window', inv, float(mg[0]))
            return
        ok = np.nonzero(mg >= 0.0)[0]
        if ok.size:
            self.cross_note_once('Can %s: next safe window in about %.0f s.' % (ids, taus[ok[0]]))
            return
        # no window with the full clearance: the cycle repeats, so the best moment of the next
        # period is the best there will ever be
        if self.hold_learned_t is None:
            self.hold_learned_t = now
        period = max(m['period'] for m in inv)
        k = max(1, min(len(mg), int(math.ceil(period / CROSS_TAU_STEP)) + 1))
        best = float(mg[:k].max())
        # Three levels when no window has the full clearance (bodies are the real can and
        # robot sizes, so a pass above r + ROBOT_R does not touch):
        #   tight: passes TIGHT_GAP apart, taken at the best moment of the period
        #   late:  after 1.5 periods, the best moment if it still passes 0.03 m apart
        #   last:  after TAKE_BEST_AFTER, the best moment anyway, so the goal is reached
        tight = -min(m['clr'] - (m['r'] + ROBOT_R + TIGHT_GAP) for m in inv)
        touch = -min(m['clr'] - (m['r'] + ROBOT_R + 0.03) for m in inv)
        at_best = mg[0] >= best - 0.05
        late = now - self.hold_learned_t > 1.5 * period and mg[0] >= touch
        last = waited > TAKE_BEST_AFTER
        if at_best and (mg[0] >= tight or late or last):
            if mg[0] < touch:
                self.get_logger().warn('No safe window for can %s in %.0f s: taking the best one '
                                       'there is (margin %+.2f m).' % (ids, waited, float(mg[0])))
            self.start_cross('tight window' if mg[0] >= tight else
                             ('close window' if mg[0] >= touch else 'best window'), inv, float(mg[0]))
            return
        self.cross_note_once('Can %s: no safe window in the next %.0f s (best margin %+.2f m), '
                             'waiting.' % (ids, CROSS_SEARCH, float(mg.max())))

    def cross_step(self, pose, now):
        """Committed: drive through at full speed and never stop or back up in the area."""
        x, y, _ = pose
        if math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < GOAL_TOL:
            self.drive(0.0, 0.0)
            self.set_state('ALIGN')
            return
        if now - self.cross_t >= CROSS_CHECK_GAP:
            self.cross_t = now
            models = self.pattern_models(now)
            st = self.cross_stretch(pose, models) if models else None
            if st is not None and st[2] <= 0.02:
                self.cross_in = True
            if (self.cross_in and (st is None or st[2] > 0.02)) or \
                    (not self.cross_in and st is None and now - self.state_t > 5.0):
                took = max(now - self.state_t, 0.1)
                if self.cross_dist > 0.5:
                    self.cross_speeds = (self.cross_speeds + [self.cross_dist / took])[-5:]
                self.get_logger().info('Out of the can\'s area (%.1f m in %.1f s, %.2f m/s).'
                                       % (self.cross_dist, took, self.cross_dist / took))
                self.progress_pose, self.progress_t = pose, now
                self.set_state('FOLLOW')
                return
        v, w = self.follow(pose)
        if self.front_min < FRONT_STOP:
            # stop only for something unmapped right in front; a mapped wall beside the
            # path (a door post) or the can further off must not slow the crossing down
            fx, fy = self.front_xy
            close = np.hypot(fx - x, fy - y) < FRONT_STOP + 0.12 if fx.size else np.zeros(0, bool)
            if close.any() and (self.matcher.sample(fx[close], fy[close])[0] > 2 * RELOC_HIT).any():
                v = 0.0
                if now - self.state_t > 25.0:
                    self.set_state('FOLLOW')              # something static: normal handling
                    return
        if self.cross_prev is not None:
            self.cross_dist += math.hypot(x - self.cross_prev[0], y - self.cross_prev[1])
        self.cross_prev = (x, y)
        self.drive(v, w)

    def backout_step(self, pose, now):
        models = self.pattern_models(now)
        st = self.cross_stretch(pose, models) if models else None
        if st is None or st[2] > 0.05 or self.rear_min < 0.25 or now - self.state_t > 5.0:
            self.drive(0.0, 0.0)
            # the path index may be ahead of the robot now: find the nearest point again
            i0 = max(0, self.path_idx - 60)
            seg = self.path[i0:self.path_idx + 1]
            if seg:
                self.path_idx = i0 + int(np.argmin([math.hypot(q[0] - pose[0], q[1] - pose[1])
                                                    for q in seg]))
            self.cross_t = -1e9
            self.hold_learned_t = None
            self.set_state('HOLD' if st is not None else 'FOLLOW')
            return
        self.drive(-DODGE_BACK, 0.0)

    def tilt_step(self, pose, now):
        """IMU tilt: the robot was hit or drove onto something low. Returns True while the
        tilt handling is in charge."""
        tilted = self.tilt > TILT_MAX
        if self.state != 'TILT':
            if not tilted:
                self.tilt_since = None
                return False
            if self.tilt_since is None:
                self.tilt_since = now
            if now - self.tilt_since < TILT_TIME:
                return False
            self.get_logger().warn('Tilted %.0f deg (IMU): hit or on something low. Stopped.'
                                   % math.degrees(self.tilt))
            self.tilt_pose, self.tilt_backed = pose, False
            self.resume_tilt = self.state
            self.level_since = None
            self.set_state('TILT')
        if tilted:
            self.level_since = None
            k = (now - self.state_t) % (TILT_BACK_AFTER + TILT_BACK_TIME)
            if now - self.state_t > TILT_BACK_AFTER and k < TILT_BACK_TIME and self.rear_min > 0.25:
                if not self.tilt_backed:
                    self.get_logger().warn('Still tilted: backing off.')
                self.tilt_backed = True
                self.drive(-0.08, 0.0)                   # off a low shelf or a can's base
            else:
                self.drive(0.0, 0.0)
            return True
        self.drive(0.0, 0.0)
        if self.level_since is None:
            self.level_since = now
        if now - self.level_since < LEVEL_TIME:
            return True
        if self.tilt_backed and self.tilt_pose is not None:
            # stuck on something the LiDAR can not see: keep the planner off that spot
            x, y, yaw = self.tilt_pose
            xs = x + np.array([0.25, 0.30, 0.35]) * math.cos(yaw)
            ys = y + np.array([0.25, 0.30, 0.35]) * math.sin(yaw)
            self.planner.force_obstacle(xs, ys, now)
            self.get_logger().warn('Marked the spot that tilted the robot as an obstacle.')
        self.get_logger().info('Level again: relocalizing.')
        self.tilt_since = None
        self.last_reloc_t = -1e9
        if not self.reloc_then(now, 'PLAN'):
            self.set_state('PLAN' if self.goal is not None and self.resume_tilt != 'IDLE' else 'IDLE')
        return True

    def drive(self, v, w):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def set_state(self, s):
        if s != self.state:
            self.get_logger().info('State: %s -> %s' % (self.state, s))
        if s == 'YIELD':
            self.clear_since = None
        self.state = s
        self.state_t = self.now()

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    # ------------------------------------------------------------ planning / following
    def plan(self, pose):
        P = self.planner
        t0 = self.now()
        P.set_obstacle_clearance(OBST_INFLATE)
        cells, start, goal = self.try_astar(pose)
        if not cells and P.obstacle_cells() > 0:
            # an obstacle in a narrow passage: allow a tighter squeeze past it
            self.get_logger().warn('No path; retrying with tight clearance (%.2f m obstacles, '
                                   '%.2f m walls).' % (OBST_INFLATE_TIGHT, INFLATE_TIGHT))
            P.set_obstacle_clearance(OBST_INFLATE_TIGHT, tight_walls=True)
            cells, start, goal = self.try_astar(pose)
        if not cells and P.obstacle_cells() > 0:
            # older obstacles may be stale or fake (bad localization); keep only recent ones
            self.get_logger().warn('Still no path; forgetting obstacles older than 10 s.')
            P.clear_obstacles(older_than=self.now() - 10.0)
            P.set_obstacle_clearance(OBST_INFLATE_TIGHT, tight_walls=True)
            cells, start, goal = self.try_astar(pose)
        P.set_obstacle_clearance(OBST_INFLATE)
        if not cells:
            return False
        self.path = [P.to_world(r, c) for r, c in cells]
        if goal == P.to_cell(self.goal[0], self.goal[1]):
            self.path[-1] = (self.goal[0], self.goal[1])   # end exactly on the clicked point
        self.path_idx = 0
        self.publish_path()
        length = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(self.path, self.path[1:]))
        self.get_logger().info('Path: %d points, %.1f m, planned in %.2f s '
                               '(%d obstacle cells, AMCL std %.2f m)'
                               % (len(self.path), length, self.now() - t0,
                                  P.obstacle_cells(), self.loc_std))
        return True

    def try_astar(self, pose):
        P = self.planner
        rs, cs = P.to_cell(pose[0], pose[1])
        rg, cg = P.to_cell(self.goal[0], self.goal[1])
        start, goal = P.nearest_free(rs, cs), P.nearest_free(rg, cg)
        if start is None or goal is None:
            self.get_logger().warn('No free cell near the %s (AMCL std %.2f m).'
                                   % ('robot' if start is None else 'goal', self.loc_std))
            return [], start, goal
        cells = P.astar(start, goal)
        if not cells:
            self.get_logger().warn('A* found no path: robot (%.2f, %.2f), goal (%.2f, %.2f), AMCL std '
                                   '%.2f m.' % (pose[0], pose[1], self.goal[0], self.goal[1], self.loc_std))
        return cells, start, goal

    def remaining(self, path, idx):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[idx:], path[idx + 1:]))

    def local_replan(self, pose):
        """RRT* around the blocked stretch of the global path. True if the path was patched."""
        P = self.planner
        path, idx = self.path, self.path_idx
        # where the blocked stretch starts and ends along the path ahead
        first, last, travelled = None, None, 0.0
        for i in range(idx, len(path)):
            if i > idx:
                travelled += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            if travelled > LOCAL_WINDOW:
                break
            r, c = P.to_cell(*path[i])
            if P.inside(r, c) and P.blocked[r, c]:
                if first is None:
                    first = i
                last = i
        if first is None:
            return False
        # local goal: the first free path point at least LOCAL_PAST beyond the blocked stretch
        j, past = None, 0.0
        for i in range(last + 1, len(path)):
            past += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            r, c = P.to_cell(*path[i])
            if past >= LOCAL_PAST and P.inside(r, c) and not P.blocked[r, c]:
                j = i
                break
        if j is None:
            return False                       # blocked right up to the goal: global replan
        start = (pose[0], pose[1])
        if not self.rrt.free(*start):
            rs = P.nearest_free(*P.to_cell(*start))
            if rs is None:
                return False
            start = P.to_world(*rs)
        t0 = time.time()
        local, nodes, edges = self.rrt.plan(start, path[j])
        if local is None and P.obstacle_cells() > 0:
            # narrow passage: squeeze past with the tight clearances, as task2 does for A*
            P.set_obstacle_clearance(OBST_INFLATE_TIGHT, tight_walls=True)
            if not self.rrt.free(*path[j]) or not self.rrt.free(*start):
                P.set_obstacle_clearance(OBST_INFLATE)
            else:
                local, nodes, edges = self.rrt.plan(start, path[j])
                P.set_obstacle_clearance(OBST_INFLATE)
                if local is not None:
                    self.get_logger().info('RRT*: used the tight clearance (%.2f m obstacles).'
                                           % OBST_INFLATE_TIGHT)
        dt = time.time() - t0
        self.publish_tree(edges)
        if local is None:
            self.get_logger().warn('RRT* found no local path in %d nodes (%.2f s); '
                                   'falling back to A* for the whole path.' % (len(nodes), dt))
            return False
        self.rrt_count += 1
        old_len = path_length(path[idx:j + 1])
        tree_len = path_length(local)
        local = self.rrt.smooth(local)               # shortcut smoothing of the RRT* path
        new_pts = densify(local, P.res)
        self.path = new_pts + list(path[j + 1:])
        self.path_idx = 0
        self.publish_path()
        self.publish_local(local)
        new_len = path_length(local)
        if self.rrt.first_cost - tree_len > 0.05:
            how = 'first solution %.1f m, rewiring cut it to %.1f m' % (self.rrt.first_cost, tree_len)
        else:
            how = 'first solution %.1f m, rewiring found nothing shorter' % self.rrt.first_cost
        how += ', smoothing %.1f m' % new_len
        self.get_logger().info(
            'RRT* local replan #%d: %d nodes, %d waypoints, %.1f m around the obstacle '
            '(%s; blocked stretch of global path %.1f m), %.2f s; joined the global path '
            'again at (%.2f, %.2f).'
            % (self.rrt_count, len(nodes), len(local), new_len, how, old_len, dt,
               path[j][0], path[j][1]))
        return True

    def publish_local(self, pts):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.local_pub.publish(msg)

    def publish_tree(self, edges):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = 'rrt_star', 0, Marker.LINE_LIST, Marker.ADD
        m.scale.x = 0.01
        m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.6, 1.0, 0.8
        m.pose.orientation.w = 1.0
        for a, b in edges:
            m.points.append(Point(x=float(a[0]), y=float(a[1]), z=0.02))
            m.points.append(Point(x=float(b[0]), y=float(b[1]), z=0.02))
        self.tree_pub.publish(m)

    def replan_on_the_move(self, pose, now, block_dist):
        """Replan without stopping. Returns True if the state changed (caller returns).

        If the only way round is a long detour and the block is close, wait for it
        (moving obstacles usually pass in a few seconds).
        """
        self.last_replan_t = now
        old_path, old_idx = self.path, self.path_idx
        old_len = self.remaining(old_path, old_idx)
        self.get_logger().info('Obstacle on the path %.1f m ahead, replanning.' % block_dist)
        if block_dist < RRT_STOP_DIST:
            self.drive(0.0, 0.0)           # the timer is busy while planning: do not drive blind
        if self.local_replan(pose):
            new_len = self.remaining(self.path, 0)
            if block_dist < 2.0 and new_len > DETOUR_RATIO * old_len + 2.0:
                self.get_logger().info('Detour %.1f m vs %.1f m: waiting for the path to clear.'
                                       % (new_len, old_len))
                self.old_path, self.old_idx = old_path, old_idx
                self.path, self.path_idx = old_path, old_idx
                self.set_state('YIELD')
                return True
            self.blocked_since = None
            self.progress_pose, self.progress_t = pose, now
            return False
        if not self.plan(pose):
            self.path, self.path_idx = old_path, old_idx
            self.old_path, self.old_idx = old_path, old_idx
            self.set_state('YIELD')
            return True
        new_len = self.remaining(self.path, 0)
        if block_dist < 2.0 and new_len > DETOUR_RATIO * old_len + 2.0:
            self.get_logger().info('Detour %.1f m vs %.1f m: waiting for the path to clear.'
                                   % (new_len, old_len))
            self.old_path, self.old_idx = old_path, old_idx
            self.path, self.path_idx = old_path, old_idx
            self.set_state('YIELD')
            return True
        self.blocked_since = None
        self.progress_pose, self.progress_t = pose, now
        return False

    def follow(self, pose):
        """Look-ahead path follower from Lab 3. Returns (v, w)."""
        x, y, yaw = pose
        n = len(self.path)
        best, best_d = self.path_idx, float('inf')
        for i in range(self.path_idx, min(n, self.path_idx + 20)):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best, best_d = i, d
        self.path_idx = best
        idx = best
        while idx < n - 1 and math.hypot(self.path[idx][0] - x, self.path[idx][1] - y) < LOOKAHEAD:
            idx += 1
        tx, ty = self.path[idx]
        err = wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        w = max(-MAX_ANG, min(MAX_ANG, 2.0 * err))
        if abs(err) > ROTATE_IN_PLACE:
            return 0.0, w
        dist_goal = math.hypot(self.path[-1][0] - x, self.path[-1][1] - y)
        v = MAX_LIN * max(0.0, math.cos(err))     # slows less in gentle turns
        v = min(v, 0.8 * dist_goal + 0.04)
        return v, w

    # ------------------------------------------------------------ states
    def idle_step(self, pose, now):
        if self.goals:
            self.goal = self.goals.pop(0)
            self.planner.trail_block = None
            self.detour_tried = set()
            self.goal_t0 = now
            self.fails = 0
            self.cleared_all = False
            self.set_state('PLAN')

    def plan_step(self, pose, now):
        self.drive(0.0, 0.0)
        if self.plan(pose):
            self.need_replan = False
            self.blocked_since = None
            self.progress_pose, self.progress_t = pose, now
            self.set_state('FOLLOW')
        else:
            self.fails += 1
            if self.fails >= 3 and not self.cleared_all:
                # last try: forget every LiDAR obstacle; anything still there is seen again
                self.get_logger().warn('Clearing all LiDAR obstacles and retrying.')
                self.planner.clear_obstacles()
                self.cleared_all, self.fails = True, 0
                self.set_state('WAIT')
            elif self.fails >= 3:
                self.get_logger().error('Giving up on this goal.')
                self.set_state('IDLE')
            else:
                self.set_state('WAIT')      # don't drive blind; retry in a moment

    def wait_step(self, pose, now):
        self.drive(0.0, 0.0)
        if now - self.state_t > 1.0:
            self.set_state('PLAN')

    def backup_step(self, pose, now):
        if now - self.state_t > 1.2 or self.rear_min < 0.25:
            self.drive(0.0, 0.0)
            self.set_state('PLAN')
        else:
            self.drive(-0.1, 0.0)

    def follow_step(self, pose, now):
        x, y, yaw = pose
        # path end = the goal, or the closest free point if the goal is inside inflation
        if math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < GOAL_TOL:
            self.drive(0.0, 0.0)
            self.set_state('ALIGN')
            return

        # a learned can's area ahead: go if the whole crossing is clear, else stop at
        # the wait spot outside its area (HOLD) and time the crossing from there
        cap = self.cross_follow(pose, now)
        if cap == 'done':
            return

        # a new obstacle appeared; replan if it blocks the path ahead
        if self.need_replan:
            d = self.planner.blocked_ahead(self.path, self.path_idx, CHECK_AHEAD)
            if d is None:
                self.need_replan = False
            elif d < NEAR_BLOCK or now - self.last_replan_t > REPLAN_MIN_GAP:
                self.need_replan = False
                if self.replan_on_the_move(pose, now, d):
                    return

        v, w = self.follow(pose)
        if cap is not None:
            v = min(v, cap)

        if self.front_min < FRONT_STOP and v > 0.0:
            v = 0.0
            if self.blocked_since is None:
                self.blocked_since = now
            elif now - self.blocked_since > 2.0:
                if self.loc_std > LOC_STD_MAX and now - self.last_reloc_t > RELOC_GAP:
                    # blocked while AMCL is unsure: likely a wall we think is elsewhere
                    if self.reloc_then(now, 'BACKUP'):
                        return
                n = self.planner.force_obstacle(*self.front_xy, now)
                self.get_logger().warn(
                    'Front blocked: marked %d LiDAR points ahead as an obstacle '
                    '(AMCL std %.2f m), backing up and replanning.' % (n, self.loc_std))
                self.set_state('BACKUP')
                return
        else:
            self.blocked_since = None

        moved = math.hypot(x - self.progress_pose[0], y - self.progress_pose[1])
        turned = abs(wrap_angle(yaw - self.progress_pose[2]))
        if moved > 0.10 or turned > 0.5:
            self.progress_pose, self.progress_t = pose, now
        elif now - self.progress_t > STUCK_TIME:
            self.get_logger().warn('No progress, backing up and replanning.')
            self.set_state('BACKUP')
            return

        self.drive(v, w)

    def yield_step(self, pose, now):
        # wait for an obstacle to clear the old path, or take the detour
        self.drive(0.0, 0.0)
        if self.planner.blocked_ahead(self.old_path, self.old_idx, CHECK_AHEAD) is not None:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = now
        if self.clear_since is not None and now - self.clear_since > YIELD_CLEAR_TIME:
            self.clear_since = None
            self.get_logger().info('Path clear again, continuing.')
            self.path, self.path_idx = self.old_path, self.old_idx
            self.publish_path()
            self.need_replan = False
            self.blocked_since = None
            self.progress_pose, self.progress_t = pose, now
            self.set_state('FOLLOW')
        elif now - self.state_t > YIELD_TIME:
            self.get_logger().info('Still blocked after %.0f s, taking the detour.' % YIELD_TIME)
            self.set_state('PLAN')

    def align_step(self, pose, now):
        err = wrap_angle(self.goal[2] - pose[2])
        if abs(err) < YAW_TOL:
            self.drive(0.0, 0.0)
            self.get_logger().info('Goal reached at (%.2f, %.2f) in %.1f s'
                                   % (pose[0], pose[1], now - self.goal_t0))
            self.set_state('IDLE')
            return
        turn = max(-MAX_ANG, min(MAX_ANG, 2.0 * err))
        if abs(turn) < 0.25:
            turn = math.copysign(0.25, turn)
        self.drive(0.0, turn)

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.now()
        pose = self.pose()
        if pose is None:
            self.drive(0.0, 0.0)          # no map pose: stop, never keep the last command
            return
        self.update_rtf(now)
        while self.tracker.log:
            self.get_logger().info(self.tracker.log.pop(0))
        if self.state not in ('IDLE', 'RELOC') and self.tilt_step(pose, now):
            return

        # AMCL lost (std high for a while): stop and relocalize by scan matching
        lost = self.track_localization(now)
        if self.state == 'RELOC':
            self.drive(0.0, 0.0)
            if now - self.state_t > 2.0:                 # give AMCL a moment to settle
                self.lost_since = None
                self.set_state(self.resume_state)
            return
        if lost and self.state != 'IDLE' and now - self.last_reloc_t > RELOC_GAP:
            self.drive(0.0, 0.0)
            if self.reloc_then(now, 'PLAN'):
                return
        if self.state != 'IDLE' and self.fit_lost(now):
            # the scan does not fit the map: the pose is wrong, so driving on it is blind
            if now - self.lost_note_t > 5.0:
                self.get_logger().warn('Scan does not fit the map here (%.0f%% of beams on walls, '
                                       'AMCL std %.2f m): stopped, relocalizing.'
                                       % (100 * self.fit, self.loc_std))
                self.lost_note_t = now
            if now - self.last_reloc_t > RELOC_GAP_LOST and self.reloc_then(now, 'PLAN'):
                return
            self.drive(0.0, 0.4)            # a slow turn shows the matcher a new view
            return

        # one method per state: idle_step, plan_step, follow_step, hold_step, cross_step ...
        getattr(self, self.state.lower() + '_step')(pose, now)


def main(args=None):
    rclpy.init(args=args)
    task2 = Task2()
    try:
        rclpy.spin(task2)
    except KeyboardInterrupt:
        pass
    finally:
        task2.drive(0.0, 0.0)
        task2.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
