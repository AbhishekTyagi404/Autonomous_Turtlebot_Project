#!/usr/bin/env python3
"""ME 597 Final Project - Task 3: search for the red, green and blue balls and localize them.

Pipeline (ideas carried over from the drone visual SLAM and the Lab 4 tracker):
  * Search: the map from Task 1 is known, so at start the node picks a short tour
    of viewpoints that together see the whole floor (next best view: most unseen
    floor per second of driving + spinning). At each viewpoint it spins once.
  * Detection: HSV colour masks for pure red / green / blue plus shape checks
    (the orange cricket ball and duller red bricks are rejected).
  * Bearing: pinhole camera model, using the camera pose at the image timestamp.
  * Range: LiDAR hits along that bearing, circle fit -> ball centre. The ball's
    size in the image is the fallback and a cross check.
  * Fusion: one Kalman filter per colour over all sightings, with outlier gating.
  * A colour is published on /red_pos, /green_pos, /blue_pos once confirmed.
  * Driving reuses Task 2: A* on the inflated map, LiDAR obstacle layer,
    look-ahead path follower, safety stop and recovery.
  * Moving cans: the same code as Task 2. Each can's motion is learned from the LiDAR
    (a lane or a circle, in its own clock), the robot goes round its area or waits
    outside it and crosses in a gap; viewpoints and closer looks are never placed
    where a can passes, and a spin is cut short if one is found there.
"""

import heapq
import math
import os
import threading

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import Buffer, TransformListener


# ---------------------------------------------------------------- tunables: driving (as Task 2)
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
GOAL_TOL = 0.20          # m (viewpoints need no precision)
FRONT_STOP = 0.28        # m from the LiDAR
FRONT_HALF_ANGLE = math.radians(30)
STUCK_TIME = 5.0         # s
LOC_STD_MAX = 0.35       # m; LiDAR obstacles are only added while AMCL is at least this confident
FORCE_RANGE = 0.8        # m; when blocked, hits this close in front are added as obstacles
CLEAR_MARGIN = 0.12      # m; LiDAR beams erase obstacle cells up to this far short of their hit
REPLAN_MIN_GAP = 1.0     # s between replans, unless the block is close ahead
NEAR_BLOCK = 1.0         # m; a block this close ahead is handled at once

# ---------------------------------------------------------------- tunables: search
VIEW_RANGE = 4.0         # m; floor closer than this (and in line of sight) counts as seen
VIEW_STEP = 0.5          # m; spacing of candidate viewpoints
COVER_GOAL = 0.97        # stop adding viewpoints once this share of the floor is covered
SKIP_SEEN = 0.85         # skip a viewpoint once this share of its floor was seen on the way
MAX_TOUR_PASSES = 6      # tours planned in total (later ones only cover floor not seen yet)
REPLAN_HIDDEN = 0.70     # replan if less than this share of a viewpoint's floor was really seen
MIN_VIEW_GAIN = 15       # a viewpoint must add at least this many new 0.1 m floor cells
SCAN_SPEED = 1.0         # rad/s while spinning at a viewpoint
SPIN_TIME_EST = 7.0      # s per viewpoint spin, used when choosing viewpoints
TRAVEL_SPEED_EST = 0.2   # m/s, used when choosing viewpoints
APPROACH_DIST = 1.3      # m; go this close to a ball that has no LiDAR fix yet
LOOK_OFFSETS = (0.0, 0.45, -0.45)   # rad; headings tried (relative to the ball) on a closer look
MAX_APPROACHES = 5       # closer looks per ball in total
APPROACH_MOVED = 0.5     # m; a ball estimate that moved this much since the last look earns a new one
MAX_TIME = 600.0         # s; give up after this long

# ---------------------------------------------------------------- tunables: perception
CAM_X, CAM_Y = 0.069, -0.047   # camera_rgb_frame in base_footprint (URDF), used if TF is missing
IMG_HFOV = 1.02974       # rad (Gazebo camera)
PROC_WIDTH = 640         # images are shrunk to this width before processing
BALL_RADIUS = 0.15       # m
BALL_SLICE_R = 0.15      # m; radius of the ball where the LiDAR plane cuts it (centre z 0.11, LiDAR z 0.13)
FIT_R_MIN, FIT_R_MAX = 0.10, 0.20   # m; a LiDAR circle fit this size is a ball (cricket ball cut is 0.22)
FIT_RMS_MAX = 0.015      # m; LiDAR points must lie this close to the fitted circle
STATIC_GAP = 0.07        # m; LiDAR hits closer than this to a mapped wall or leg are not the ball
PROCESS_PERIOD = 0.2     # s between processed images
COLOURS = {
    # name: list of (H low, H high) bands in OpenCV hue (0..180), min saturation, min value
    'red':   ([(0, 6), (174, 180)], 200, 40),   # narrow band: orange cricket ball (H about 15) is out
    'green': ([(50, 70)], 150, 40),
    'blue':  ([(110, 130)], 150, 40),
}
MIN_BLOB_PX = 30         # px^2 at PROC_WIDTH
MIN_EXTENT = 0.55        # blob area / bounding box area (a disc is 0.785)
MAX_ASPECT = 2.6         # width / height (a ball half sunk in the floor looks wide)
LIDAR_MATCH = 0.4        # LiDAR and camera ranges must agree within max(this, 25%)
CONFIRM_N = 3            # sightings needed before a colour is published
CONFIRM_STD = 0.10       # m; position std needed before a colour is published
LIDAR_SIGMA = 0.05       # m; measurement noise with a LiDAR fix
CAM_RANGE_SIGMA = 0.15   # share of range; measurement noise of camera-only range
CAM_BEARING_SIGMA = 0.02  # rad

# ---------------------------------------------------------------- tunables: scan matching
# AMCL (60 beams, sigma_hit 0.2) can be 0.1 to 0.3 m off. Before a sighting is used, every LiDAR
# scan is aligned to the map that AMCL uses (2D version of the ICP odometry in the drone code).
ICP_MAP_NAME = 'sync_classroom_map'   # the map AMCL localizes on, so poses stay in its frame
ICP_ITERS = 20
ICP_MAX_SHIFT = 0.40      # m; larger corrections are not trusted
ICP_MAX_TURN = math.radians(8)
ICP_MIN_POINTS = 60
ICP_GOOD_DIST = 0.05      # m; a point this close to a mapped wall counts as matched
ICP_MIN_SHARE = 0.45      # share of matched points needed to accept the correction

# ---------------------------------------------------------------- tunables: moving cans (as Task 2)
RELOC_HIT = 0.08         # m; a beam end this close to a mapped wall is on the wall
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

MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
         (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def load_map(name):
    """Read <package>/maps/<name>.yaml and its image with relative paths only."""
    maps_dir = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'maps')
    meta = {}
    with open(os.path.join(maps_dir, name + '.yaml')) as f:
        for line in f:
            if ':' in line and not line.strip().startswith('#'):
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()
    res = float(meta['resolution'])
    origin = [float(v) for v in meta['origin'].strip('[]').split(',')]
    occ_th = float(meta.get('occupied_thresh', 0.65))
    free_th = float(meta.get('free_thresh', 0.25))
    negate = int(meta.get('negate', 0))
    img = cv2.imread(os.path.join(maps_dir, meta['image'].strip('"\'')), cv2.IMREAD_GRAYSCALE)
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
        self.occ, self.free, self.res, self.ox, self.oy = occ, free, res, ox, oy
        self.h, self.w = occ.shape
        # one isolated occupied pixel is map noise and can close a doorway once inflated
        n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT)
        occ = occ & (n > 1)
        walls = occ | ~free                          # unknown counts as wall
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

    def add_scan(self, xs, ys, now):
        """Add LiDAR hit points (map frame). Returns True if the obstacle layer changed."""
        rows = ((ys - self.oy) // self.res).astype(int)
        cols = ((xs - self.ox) // self.res).astype(int)
        ok = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
        rows, cols = rows[ok], cols[ok]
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
        rows = ((ys - self.oy) // self.res).astype(int)
        cols = ((xs - self.ox) // self.res).astype(int)
        ok = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
        rows, cols = rows[ok], cols[ok]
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
                e = e + BAND_COST_IN * (d < m['wclr'] + WAIT_EXTRA)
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
        rows = ((ys[ok] - self.oy) // self.res).astype(int)
        cols = ((xs[ok] - self.ox) // self.res).astype(int)
        inside = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
        rows, cols = rows[inside], cols[inside]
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

    def path_blocked(self, path, start_idx, length):
        """True if any point of the next `length` metres of path is blocked."""
        return self.blocked_ahead(path, start_idx, length) is not None



# =========================================================================== #
#  Moving cans (same code as Task 2): track, learn the motion, time the crossing
# =========================================================================== #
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


# =========================================================================== #
#  Perception: detection, camera model, measurement, fusion
# =========================================================================== #
class BallDetector:
    """Colour mask + shape checks (Lab 4 detector, extended to three colours)."""

    def __init__(self):
        self.kernel = np.ones((3, 3), np.uint8)

    def detect(self, rgb):
        """rgb: HxWx3 uint8. Returns {colour: (cx, w)} in full resolution pixels."""
        H0, W0 = rgb.shape[:2]
        s = PROC_WIDTH / float(W0) if W0 > PROC_WIDTH else 1.0
        img = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else rgb
        H, W = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        out = {}
        for name, (bands, s_min, v_min) in COLOURS.items():
            m = np.zeros((H, W), np.uint8)
            for lo, hi in bands:
                m |= cv2.inRange(hsv, np.array([lo, s_min, v_min]), np.array([hi, 255, 255]))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=2)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best, best_area = None, 0.0
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_BLOB_PX:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                if x <= 1 or x + w >= W - 1:
                    continue        # cut by the image side: the centre would be biased
                if area / float(w * h) < MIN_EXTENT:
                    continue
                if w > MAX_ASPECT * h or h > 1.6 * w:
                    continue        # long thin blob: not a ball
                if area > best_area:
                    best_area, best = area, (x + w / 2.0, float(w))
            if best is not None:
                out[name] = (best[0] / s, best[1] / s)
        return out


class Camera:
    """Pinhole model of the Gazebo camera."""

    def __init__(self, width=1920, hfov=IMG_HFOV):
        self.set_width(width, hfov)

    def set_width(self, width, hfov=IMG_HFOV):
        self.width = width
        self.f = (width / 2.0) / math.tan(hfov / 2.0)

    def bearing(self, cx):
        """Angle to the pixel column, + = left (ROS convention)."""
        return math.atan2(self.width / 2.0 - cx, self.f)

    def range_from_width(self, cx, w):
        """Distance to the ball centre from its width in the image."""
        f_eff = math.hypot(self.f, cx - self.width / 2.0)
        phi = math.atan((w / 2.0) / f_eff)
        return BALL_RADIUS / max(math.sin(phi), 1e-6)


def fit_circle(xs, ys):
    """Algebraic (Kasa) least squares circle fit. Returns (cx, cy, r) or None."""
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    b = xs * xs + ys * ys
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return cx, cy, math.sqrt(r2)


class ScanMatcher:
    """Aligns a LiDAR scan to the map: Gauss Newton on the distance from each beam end
    to the nearest mapped wall (a distance field, so no point pairing is needed)."""

    def __init__(self, occ, res, ox, oy):
        n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT)
        walls = occ & (n > 1)
        self.res, self.ox, self.oy = res, ox, oy
        self.dist = (cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * res).astype(np.float32)
        self.gx = cv2.Sobel(self.dist, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res)
        self.gy = cv2.Sobel(self.dist, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res)
        self.h, self.w = walls.shape

    def sample(self, xs, ys):
        c = ((xs - self.ox) / self.res).astype(np.int32)
        r = ((ys - self.oy) / self.res).astype(np.int32)
        ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
        r, c = np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)
        d = np.where(ok, self.dist[r, c], 1.0)
        return d, np.where(ok, self.gx[r, c], 0.0), np.where(ok, self.gy[r, c], 0.0)

    def match(self, px, py, yaw, ranges, angles):
        """Scan taken by a sensor at (px, py, yaw). Returns the correction
        (dx, dy, dyaw) that best fits the map, or None if the fit is poor."""
        if len(ranges) < ICP_MIN_POINTS:
            return None
        lx, ly = ranges * np.cos(angles), ranges * np.sin(angles)
        dx = dy = dth = 0.0
        for it in range(ICP_ITERS):
            th = yaw + dth
            ct, st = math.cos(th), math.sin(th)
            xs = px + dx + ct * lx - st * ly
            ys = py + dy + st * lx + ct * ly
            d, gx, gy = self.sample(xs, ys)
            cut = max(0.10, 0.40 * (1.0 - it / ICP_ITERS))      # ignore points far from any wall
            w = (d < cut).astype(np.float64)
            if w.sum() < ICP_MIN_POINTS:
                return None
            jt = gx * (-st * lx - ct * ly) + gy * (ct * lx - st * ly)
            J = np.stack([gx, gy, jt], axis=1) * w[:, None]
            H = J.T @ J + np.diag([1e-3, 1e-3, 1e-2])
            step = -np.linalg.solve(H, J.T @ (d * w))
            dx, dy, dth = dx + step[0], dy + step[1], dth + step[2]
            if abs(step[0]) + abs(step[1]) < 1e-3 and abs(step[2]) < 1e-3:
                break
        if math.hypot(dx, dy) > ICP_MAX_SHIFT or abs(dth) > ICP_MAX_TURN:
            return None
        th = yaw + dth
        xs = px + dx + math.cos(th) * lx - math.sin(th) * ly
        ys = py + dy + math.sin(th) * lx + math.cos(th) * ly
        share = float((self.sample(xs, ys)[0] < ICP_GOOD_DIST).mean())
        if share < ICP_MIN_SHARE:
            return None
        return dx, dy, dth


def apply_fix(x, y, yaw, fix):
    """Move a pose by a scan matcher correction made about the pivot (sensor position)."""
    if fix is None:
        return x, y, yaw
    dx, dy, dth, pvx, pvy = fix
    c, s = math.cos(dth), math.sin(dth)
    rx, ry = x - pvx, y - pvy
    return pvx + c * rx - s * ry + dx, pvy + s * rx + c * ry + dy, yaw + dth


def measure_ball(cam_pose, bearing, r_cam, scan_xy, static_dist=None):
    """Ball centre in the map frame from a camera bearing plus LiDAR hits.

    cam_pose: (x, y, yaw) of the camera in the map frame at the image time.
    scan_xy:  (xs, ys) LiDAR hit points in the map frame, or None.
    static_dist: function giving each point's distance to the nearest mapped wall or
              furniture; hits on mapped things (e.g. table legs) are never the ball.
    Returns (z, R, used_lidar).
    """
    cx0, cy0, yaw = cam_pose
    th = yaw + bearing
    u = np.array([math.cos(th), math.sin(th)])
    if scan_xy is not None and len(scan_xy[0]):
        rel_x, rel_y = scan_xy[0] - cx0, scan_xy[1] - cy0
        along = rel_x * u[0] + rel_y * u[1]
        perp = np.abs(rel_x * u[1] - rel_y * u[0])
        sel = (along > 0.15) & (along < VIEW_RANGE) & (perp < 0.22)
        if static_dist is not None and sel.any():
            sel[sel] = static_dist(scan_xy[0][sel], scan_xy[1][sel]) > STATIC_GAP
        if sel.any():
            # only the FIRST object along the ray can be trusted: if something stands in
            # front of the ball (e.g. the cricket ball), the LiDAR is not used and the
            # robot later looks again from a spot with a clear view
            a0 = along[sel].min()
            clus = sel & (along < a0 + 0.30)
            xs, ys = scan_xy[0][clus], scan_xy[1][clus]
            centre, ball_shaped = None, False
            if len(xs) >= 5:
                fit = fit_circle(xs, ys)
                if fit is not None and FIT_R_MIN < fit[2] < FIT_R_MAX:
                    rms = math.sqrt(float(np.mean((np.hypot(xs - fit[0], ys - fit[1]) - fit[2]) ** 2)))
                    if rms < FIT_RMS_MAX and (fit[0] - cx0) * u[0] + (fit[1] - cy0) * u[1] > a0:
                        centre, ball_shaped = np.array([fit[0], fit[1]]), True
            if centre is None:
                centre = np.array([cx0, cy0]) + (a0 + BALL_SLICE_R) * u
            r_lidar = math.hypot(centre[0] - cx0, centre[1] - cy0)
            tol = max(LIDAR_MATCH, 0.25 * r_cam)
            # a ball partly hidden or cut by the image edge looks smaller, so the camera range
            # is too long, never much too short: a clear ball shaped LiDAR fit nearer is trusted
            if abs(r_lidar - r_cam) <= tol or (ball_shaped and 0.35 * r_cam < r_lidar < r_cam + tol):
                return centre, (LIDAR_SIGMA ** 2) * np.eye(2), True
    # camera only: range from the ball's size in the image
    z = np.array([cx0, cy0]) + r_cam * u
    J = np.array([[u[0], -r_cam * u[1]], [u[1], r_cam * u[0]]])
    R = J @ np.diag([(CAM_RANGE_SIGMA * r_cam) ** 2, CAM_BEARING_SIGMA ** 2]) @ J.T + 1e-6 * np.eye(2)
    return z, R, False


class BallFilter:
    """Kalman filter for one ball. The balls do not move, so the state is just (x, y)."""

    GATE = 13.8          # chi-square 99.9% for 2 dof

    def __init__(self):
        self.x, self.P = None, None
        self.n, self.n_lidar, self.rejects = 0, 0, 0

    def update(self, z, R, lidar):
        if self.x is None:
            self.x, self.P = z.copy(), R.copy()
            self.n, self.n_lidar, self.rejects = 1, int(lidar), 0
            return True
        y = z - self.x
        S = self.P + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.GATE:
            self.rejects += 1
            if self.rejects >= 4 and (lidar or self.n_lidar == 0):
                # the old estimate keeps disagreeing with new sightings: start again
                self.x, self.P = z.copy(), R.copy()
                self.n, self.n_lidar, self.rejects = 1, int(lidar), 0
            return False
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K) @ self.P
        self.n += 1
        self.n_lidar += int(lidar)
        self.rejects = 0
        return True

    def std(self):
        return float('inf') if self.P is None else math.sqrt(float(np.linalg.eigvalsh(self.P).max()))

    def confirmed(self):
        return self.n >= CONFIRM_N and self.n_lidar >= 1 and self.std() < CONFIRM_STD


# =========================================================================== #
#  Search: viewpoints that together see the whole floor
# =========================================================================== #
_GRAPH_CACHE = {}


def grid_dijkstra(trav, start):
    """Distance in cells from start to every cell (8 neighbours, no corner cutting).
    The grid graph is built once per grid and searched with scipy (compiled code), so a
    tour replan does not hog the CPU that AMCL and Gazebo need."""
    h, w = trav.shape
    key = (id(trav), h, w, int(trav.sum()))
    G = _GRAPH_CACHE.get(key)
    if G is None:
        rows, cols, wts = [], [], []
        idx = np.arange(h * w).reshape(h, w)
        for dr, dc, step in MOVES:
            r0, r1 = max(0, -dr), h - max(0, dr)
            c0, c1 = max(0, -dc), w - max(0, dc)
            ok = trav[r0:r1, c0:c1] & trav[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            if dr and dc:
                ok &= trav[r0:r1, c0 + dc:c1 + dc] & trav[r0 + dr:r1 + dr, c0:c1]
            rows.append(idx[r0:r1, c0:c1][ok])
            cols.append(idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc][ok])
            wts.append(np.full(int(ok.sum()), step))
        G = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(h * w, h * w))
        _GRAPH_CACHE.clear()
        _GRAPH_CACHE[key] = G
    s = int(start[0]) * w + int(start[1])
    if not trav[int(start[0]), int(start[1])]:
        out = np.full(h * w, np.inf)
        out[s] = 0.0
        return out.reshape(h, w)
    return sp_dijkstra(G, indices=s).reshape(h, w)


def grid_dijkstra_py(trav, start):
    """Pure Python version of grid_dijkstra (kept for checking)."""
    h, w = trav.shape
    t = trav.ravel().tolist()
    INF = float('inf')
    dist = [INF] * (h * w)
    s = start[0] * w + start[1]
    dist[s] = 0.0
    heap = [(0.0, s)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        r, c = divmod(i, w)
        for dr, dc, step in MOVES:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            j = nr * w + nc
            if not t[j]:
                continue
            if dr and dc and (not t[r * w + nc] or not t[nr * w + c]):
                continue
            nd = d + step
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return np.array(dist).reshape(h, w)


class ViewGrid:
    """Coarse (0.1 m) grid for planning where to look. Floor cells count as seen when
    they are in line of sight (walls and LiDAR obstacles block it) within VIEW_RANGE."""

    def __init__(self, planner):
        P = self.P = planner
        self.k = k = 2                                   # 0.05 m map cells -> 0.1 m cells
        self.res = P.res * k
        self.Hc, self.Wc = int(math.ceil(P.h / k)), int(math.ceil(P.w / k))
        walls = P.occ | ~P.free
        d_wall = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 3) * P.res
        self.wall_c = self.block(walls, True, 'any')
        self.robot_c = self.block(~P.static_normal, False, 'all')
        self.target_c = self.block(P.free & (d_wall >= 0.12), False, 'any')
        angles = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        dists = np.arange(self.res / 2, VIEW_RANGE, self.res / 2)
        self.dr = np.outer(np.sin(angles), dists) / self.res
        self.dc = np.outer(np.cos(angles), dists) / self.res

    def block(self, a, fill, mode):
        k, P = self.k, self.P
        out = np.full((self.Hc * k, self.Wc * k), fill, dtype=bool)
        out[:P.h, :P.w] = a
        out = out.reshape(self.Hc, k, self.Wc, k)
        return out.any(axis=(1, 3)) if mode == 'any' else out.all(axis=(1, 3))

    def cell(self, x, y):
        return int((y - self.P.oy) // self.res), int((x - self.P.ox) // self.res)

    def xy(self, rc):
        return self.P.ox + (rc[1] + 0.5) * self.res, self.P.oy + (rc[0] + 0.5) * self.res

    def obstacles(self):
        """LiDAR obstacles (e.g. the cricket ball) on the coarse grid: they block the view."""
        return self.block(self.P.hits >= OBST_HITS, False, 'any')

    def visible(self, r0, c0, blockers):
        Hc, Wc = self.Hc, self.Wc
        rr = np.floor(r0 + 0.5 + self.dr).astype(int)
        cc = np.floor(c0 + 0.5 + self.dc).astype(int)
        inside = (rr >= 0) & (rr < Hc) & (cc >= 0) & (cc < Wc)
        rr, cc = np.clip(rr, 0, Hc - 1), np.clip(cc, 0, Wc - 1)
        blocked = np.cumsum(blockers[rr, cc] | ~inside, axis=1) > 0
        ok = ~blocked & self.target_c[rr, cc]
        return np.unique(rr[ok] * Wc + cc[ok])


def order_tour(trav, start, pts):
    """Visit order for the chosen viewpoints: nearest neighbour, then 2-opt on real path
    lengths, so the robot sweeps through one part of the house before the next one
    (no going back and forth)."""
    n = len(pts)
    if n < 2:
        return list(range(n))
    nodes = [start] + list(pts)
    D = np.zeros((n + 1, n + 1))
    for i, a in enumerate(nodes):
        dist = grid_dijkstra(trav, a)
        for j, b in enumerate(nodes):
            D[i, j] = dist[b[0], b[1]] if np.isfinite(dist[b[0], b[1]]) else 1e6
    D = np.minimum(D, D.T)
    order, left = [0], set(range(1, n + 1))
    while left:
        j = min(left, key=lambda q: D[order[-1], q])
        order.append(j)
        left.remove(j)
    improved = True
    while improved:                                   # open path 2-opt, start fixed
        improved = False
        for i in range(1, n):
            for j in range(i + 1, n + 1):
                a, b = order[i - 1], order[i]
                c = order[j]
                d = order[j + 1] if j + 1 <= n else None
                old = D[a, b] + (D[c, d] if d is not None else 0.0)
                new = D[a, c] + (D[b, d] if d is not None else 0.0)
                if new < old - 1e-6:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = True
    return [q - 1 for q in order[1:]]


def plan_viewpoints(planner, start_xy, log=None, grid=None, seen=None, blockers=None, reorder=False):
    """Next best view tour over the floor not seen yet.
    Returns a list of (x, y, visible_cells) in visit order."""
    G = grid if grid is not None else ViewGrid(planner)
    Hc, Wc, res = G.Hc, G.Wc, G.res
    if blockers is None:
        blockers = G.wall_c

    # only the part of the house the robot can reach
    sr, sc = G.cell(*start_xy)
    n_lab, lab = cv2.connectedComponents(G.robot_c.astype(np.uint8), connectivity=8)
    if not (0 <= sr < Hc and 0 <= sc < Wc) or lab[sr, sc] == 0:
        cand = np.argwhere(G.robot_c)
        if cand.size == 0:
            return []
        i = np.argmin((cand[:, 0] - sr) ** 2 + (cand[:, 1] - sc) ** 2)
        sr, sc = int(cand[i, 0]), int(cand[i, 1])
    reach = lab == lab[sr, sc]

    step = max(1, int(round(VIEW_STEP / res)))
    cands = [(r, c) for r, c in np.argwhere(reach) if r % step == 0 and c % step == 0]
    cands.append((sr, sc))
    vis = [G.visible(r0, c0, blockers) for r0, c0 in cands]

    seen_any = np.zeros(Hc * Wc, bool)
    for v in vis:
        seen_any[v] = True
    covered = np.zeros(Hc * Wc, bool) if seen is None else seen.copy()
    total = max(1, int(np.count_nonzero(seen_any)))     # floor that can be seen at all

    # choose viewpoints (greedy: new floor per second of driving + spinning)
    near2 = (0.6 / res) ** 2
    chosen, cur, used = [], (sr, sc), set()
    while np.count_nonzero(covered & seen_any) < COVER_GOAL * total:
        dist = grid_dijkstra(reach, cur)
        best, best_score = None, 0.0
        for i, (r, c) in enumerate(cands):
            if i in used or not np.isfinite(dist[r, c]):
                continue
            if seen is not None and (r - sr) ** 2 + (c - sc) ** 2 < near2:
                continue                      # we just spun here; look from somewhere new
            gain = int(np.count_nonzero(~covered[vis[i]]))
            if gain < MIN_VIEW_GAIN:
                continue
            score = gain / (dist[r, c] * res / TRAVEL_SPEED_EST + SPIN_TIME_EST)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        used.add(best)
        covered[vis[best]] = True
        cur = cands[best]
        chosen.append(best)

    if reorder:
        order = order_tour(reach, (sr, sc), [cands[i] for i in chosen])
    else:
        order = list(range(len(chosen)))
    tour = [G.xy(cands[chosen[q]]) + (vis[chosen[q]],) for q in order]
    if log:
        log('Search tour: %d viewpoints covering %.0f%% of the visible floor (%d candidates).'
            % (len(tour), 100.0 * np.count_nonzero(covered & seen_any) / total, len(cands)))
    return tour


# =========================================================================== #
#  Node
# =========================================================================== #
class Task3(Node):
    """Search the house for the three balls, localize them and publish their positions."""

    def __init__(self):
        super().__init__('task3_node')
        occ, free, res, ox, oy = load_map(MAP_NAME)
        self.planner = Planner(occ, free, res, ox, oy)
        self.get_logger().info('Loaded map "%s": %d x %d cells.' % (MAP_NAME, occ.shape[1], occ.shape[0]))
        try:
            m_occ, _, m_res, m_ox, m_oy = load_map(ICP_MAP_NAME)
        except Exception:
            m_occ, m_res, m_ox, m_oy = occ, res, ox, oy
        self.matcher = ScanMatcher(m_occ, m_res, m_ox, m_oy)
        self.icp_ok, self.icp_total, self.icp_shift = 0, 0, 0.0

        # Three threads, as in the drone SLAM (tracking / mapping / visualization):
        # driving never waits for image processing, and the LiDAR is always read.
        self.cg_drive = MutuallyExclusiveCallbackGroup()
        self.cg_lidar = MutuallyExclusiveCallbackGroup()
        self.cg_camera = MutuallyExclusiveCallbackGroup()
        self.lock = threading.RLock()        # guards the planner and the moving can tracker
        self.create_subscription(LaserScan, '/scan', self.scan_cb, 10, callback_group=self.cg_lidar)
        self.create_subscription(Image, '/camera/image_raw', self.image_cb, 1, callback_group=self.cg_camera)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl_cb, 10,
                                 callback_group=self.cg_drive)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.ball_pubs = {c: self.create_publisher(Point, '/%s_pos' % c, 10) for c in COLOURS}

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.detector = BallDetector()
        self.camera = Camera()
        self.filters = {c: BallFilter() for c in COLOURS}
        self.announced = set()
        self.approached = set()
        self.latest_image = None
        self.n_images, self.n_dets, self.last_status_t = 0, {c: 0 for c in COLOURS}, 0.0
        self.skipped_in_row = 0
        self.cleared_for_target = False
        self.img_dt, self.last_img_t = PROCESS_PERIOD, None   # seconds between processed images
        self.approach_count, self.approach_dirs = {c: 0 for c in COLOURS}, {c: [] for c in COLOURS}
        self.look_start_images, self.look_step, self.look_dets = 0, 0, 0
        self.approach_from = {c: None for c in COLOURS}   # estimate used for the last closer look
        self.last_replan_t = -1e9
        self.scans = []                  # recent (t, xs, ys, fix) LiDAR hits in the map frame, scan matched
        self.loc_std = float('inf')
        self.front_min = float('inf')
        self.rear_min = float('inf')
        self.front_xy = (np.zeros(0), np.zeros(0))
        self.scan_angles = None

        self.state = 'WAIT'
        self.state_t = 0.0
        self.t0 = None
        self.tour = []
        self.view = ViewGrid(self.planner)
        self.seen = np.zeros(self.view.Hc * self.view.Wc, bool)   # floor already looked at
        self.tour_passes = 0
        self.target = None
        self.target_kind = None          # 'view' or 'approach:<colour>'
        self.map_odom, self.map_odom_ok = None, True   # last good AMCL map -> odom
        self.path, self.path_idx = [], 0
        self.need_replan = False
        self.blocked_since = None
        self.progress_pose, self.progress_t = None, 0.0
        self.fails = 0
        self.spin_turned, self.last_yaw = 0.0, 0.0
        self.tracker = MovingTracker()
        self._wall = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.init_cross_state()
        self.last_jolt_t = -1e9
        self.create_subscription(Imu, '/imu', self.imu_cb, 10, callback_group=self.cg_lidar)

        self.create_timer(0.1, self.timer_cb, callback_group=self.cg_drive)
        self.create_timer(PROCESS_PERIOD, self.perception_cb, callback_group=self.cg_camera)
        self.get_logger().info('Task 3 ball search started.')

    # ------------------------------------------------------------ callbacks
    def amcl_cb(self, msg):
        c = msg.pose.covariance
        self.loc_std = math.sqrt(max(c[0], c[7], 0.0))

    def image_cb(self, msg):
        self.latest_image = msg

    def scan_cb(self, msg):
        n = len(msg.ranges)
        if self.scan_angles is None or len(self.scan_angles) != n:
            a = msg.angle_min + np.arange(n) * msg.angle_increment
            self.scan_angles = np.arctan2(np.sin(a), np.cos(a))
        r = np.asarray(msg.ranges, dtype=np.float32)
        valid = np.isfinite(r) & (r > msg.range_min)
        rr = np.where(valid, r, msg.range_max)
        a = self.scan_angles
        self.front_min = float(rr[np.abs(a) < FRONT_HALF_ANGLE].min())
        self.rear_min = float(rr[np.abs(a) > math.pi - math.radians(35)].min())

        t = self.lookup('map', msg.header.frame_id, msg.header.stamp)
        if t is None:
            return
        tx, ty, yaw = t
        use = valid & (r < VIEW_RANGE)
        xs = tx + r[use] * np.cos(a[use] + yaw)
        ys = ty + r[use] * np.sin(a[use] + yaw)
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        # hits off every mapped wall are tracked in odom (smooth); moving cans stay out of the
        # obstacle layer and are handled by their learned motion (as Task 2)
        ex, ey = tx + r * np.cos(a + yaw), ty + r * np.sin(a + yaw)
        dmap = np.where(valid, self.matcher.sample(np.where(valid, ex, 0.0), np.where(valid, ey, 0.0))[0], 0.0)
        hit = valid & (r < msg.range_max - 0.05)
        moving_beam = np.zeros(len(r), dtype=bool)
        new = hit & (dmap > NEW_OBST_GAP) & (r < TRACK_RANGE)
        odo = self.lookup('odom', msg.header.frame_id)
        if odo is not None and hit.sum() >= 10 and float((dmap[hit] < RELOC_HIT).mean()) >= 0.20:
            ox_, oy_, oyaw = odo
            idx = np.nonzero(new)[0]
            with self.lock:
                mm = self.tracker.update(ox_ + r[idx] * np.cos(a[idx] + oyaw),
                                         oy_ + r[idx] * np.sin(a[idx] + oyaw), self.now(), ox_, oy_,
                                         self.wall_now())
            moving_beam[idx[mm]] = True
        # align this scan to the map; the corrected pose and hits are used for the balls
        good = valid & (r < msg.range_max - 0.05)
        corr = self.matcher.match(tx, ty, yaw, r[good].astype(np.float64), a[good])
        self.icp_total += 1
        fix = None
        if corr is not None:
            self.icp_ok += 1
            self.icp_shift = math.hypot(corr[0], corr[1])
            fix = (corr[0], corr[1], corr[2], tx, ty)
            fx, fy, fyaw = tx + corr[0], ty + corr[1], yaw + corr[2]
            bxs = fx + r[use] * np.cos(a[use] + fyaw)
            bys = fy + r[use] * np.sin(a[use] + fyaw)
        else:
            bxs, bys = xs, ys
        self.scans.append((stamp, bxs, bys, fix))
        self.scans = self.scans[-15:]

        front = valid & (r < FORCE_RANGE) & (np.abs(a) < math.radians(50))
        self.front_xy = (tx + r[front] * np.cos(a[front] + yaw), ty + r[front] * np.sin(a[front] + yaw))
        if self.loc_std > LOC_STD_MAX:
            return
        near = (r[use] < OBST_RANGE) & ~moving_beam[use]      # moving cans leave no trail
        with self.lock:
            changed = self.planner.add_scan(xs[near], ys[near], self.now())
            # free space seen again erases old obstacle cells (moving or wrongly placed ones)
            self.planner.clear_rays(tx, ty, a + yaw, np.where(valid, r, OBST_RANGE + CLEAR_MARGIN))
        if changed and self.state == 'GO':
            self.need_replan = True

    # ------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def lookup(self, target, source, stamp=None):
        """(x, y, yaw) of `source` in `target`, at `stamp` if possible, else the latest."""
        if target == 'map' and source != 'odom' and not self.map_odom_ok and self.map_odom is not None:
            return self.odom_to_map(source, stamp)
        for when in ([Time.from_msg(stamp)] if stamp is not None else []) + [Time()]:
            try:
                t = self.tf_buffer.lookup_transform(target, source, when, timeout=Duration(seconds=0.0))
                p = t.transform.translation
                return p.x, p.y, yaw_from_quat(t.transform.rotation)
            except Exception:
                continue
        if target == 'map' and source != 'odom' and self.map_odom is not None:
            # AMCL's map -> odom is missing (AMCL fell behind on a busy machine): use
            # odometry with the last map -> odom AMCL gave; the scan matcher keeps the
            # ball sightings right meanwhile
            return self.odom_to_map(source, stamp)
        return None

    def odom_to_map(self, source, stamp=None):
        o = self.lookup('odom', source, stamp)
        if o is None:
            return None
        mx, my, myaw = self.map_odom
        c, s_ = math.cos(myaw), math.sin(myaw)
        return mx + c * o[0] - s_ * o[1], my + s_ * o[0] + c * o[1], myaw + o[2]

    def pose(self):
        return self.lookup('map', 'base_footprint')

    def camera_pose(self, stamp):
        p = self.lookup('map', 'camera_rgb_frame', stamp)
        if p is not None:
            return p
        b = self.lookup('map', 'base_footprint', stamp)
        if b is None:
            return None
        x, y, yaw = b
        return (x + CAM_X * math.cos(yaw) - CAM_Y * math.sin(yaw),
                y + CAM_X * math.sin(yaw) + CAM_Y * math.cos(yaw), yaw)

    def drive(self, v, w):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def set_state(self, s):
        if s != self.state:
            self.get_logger().info('State: %s -> %s' % (self.state, s))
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

    # ------------------------------------------------------------ perception
    def perception_cb(self):
        msg, self.latest_image = self.latest_image, None
        if msg is None:
            return
        try:
            if msg.width != self.camera.width:
                self.camera.set_width(msg.width)
            ch = 3
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
            img = img.reshape(msg.height, msg.width, ch)
            if msg.encoding.lower().startswith('bgr'):
                img = img[:, :, ::-1]
        except Exception as e:
            self.get_logger().warn('Bad image: %s' % e, throttle_duration_sec=5.0)
            return
        dets = self.detector.detect(img)
        self.n_images += 1
        t_img = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.last_img_t is not None and 0.0 < t_img - self.last_img_t < 5.0:
            self.img_dt = 0.8 * self.img_dt + 0.2 * (t_img - self.last_img_t)
        self.last_img_t = t_img
        for c in dets:
            self.n_dets[c] += 1
        now = self.now()
        if now - self.last_status_t > 5.0:
            self.last_status_t = now
            self.get_logger().info(
                'Perception: %d images, scan match %d/%d (last shift %.2f m), detections %s, estimates %s' % (
                    self.n_images, self.icp_ok, self.icp_total, self.icp_shift, dict(self.n_dets),
                    {c: ('(%.2f, %.2f) n=%d lidar=%d std=%.2f' % (f.x[0], f.x[1], f.n, f.n_lidar, f.std()))
                     if f.x is not None else '-' for c, f in self.filters.items()}))
        if dets:
            cam = self.camera_pose(msg.header.stamp)
            if cam is not None:
                t_img = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
                scan = min(self.scans, key=lambda s: abs(s[0] - t_img)) if self.scans else None
                scan_xy = None
                if scan is not None and abs(scan[0] - t_img) < 0.3:
                    scan_xy = (scan[1], scan[2])
                    cam = apply_fix(cam[0], cam[1], cam[2], scan[3])
                for colour, (cx, w) in dets.items():
                    r_cam = self.camera.range_from_width(cx, w)
                    if r_cam > 10.0:
                        continue
                    bearing = self.camera.bearing(cx)
                    r_wall = self.wall_range(cam, cam[2] + bearing)
                    if r_cam > r_wall - BALL_RADIUS:
                        # the ball is in view, so it is in front of the first wall on that ray;
                        # far too close a wall means this "ball" is a colour patch on the wall
                        if r_wall - BALL_RADIUS < 0.5 * r_cam:
                            continue
                        r_cam = r_wall - BALL_RADIUS
                    z, R, lidar = measure_ball(cam, bearing, r_cam, scan_xy,
                                               lambda x, y: self.matcher.sample(x, y)[0])
                    self.filters[colour].update(z, R, lidar)
        self.publish_balls()

    def wall_range(self, cam, th, max_r=10.0):
        """Distance from the camera to the first mapped wall along heading th."""
        P = self.planner
        for t in np.arange(0.2, max_r, P.res):
            r, c = P.to_cell(cam[0] + t * math.cos(th), cam[1] + t * math.sin(th))
            if not P.inside(r, c) or P.occ[r, c]:
                return t
        return max_r

    def publish_balls(self):
        for colour, f in self.filters.items():
            if not f.confirmed():
                continue
            if colour not in self.announced:
                self.announced.add(colour)
                self.get_logger().info('%s ball at (%.2f, %.2f), std %.3f m, %d sightings, %.1f s'
                                       % (colour.upper(), f.x[0], f.x[1], f.std(), f.n,
                                          self.now() - (self.t0 or self.now())))
            p = Point()
            p.x, p.y, p.z = float(f.x[0]), float(f.x[1]), 0.0
            self.ball_pubs[colour].publish(p)

    def all_found(self):
        return all(f.confirmed() for f in self.filters.values())

    # ------------------------------------------------------------ planning / following
    def try_astar(self, pose):
        P = self.planner
        start = P.nearest_free(*P.to_cell(pose[0], pose[1]))
        goal = P.nearest_free(*P.to_cell(self.target[0], self.target[1]))
        if start is None or goal is None:
            return []
        return P.astar(start, goal)

    def plan(self, pose):
        with self.lock:
            return self._plan(pose)

    def _plan(self, pose):
        P = self.planner
        P.set_obstacle_clearance(OBST_INFLATE)
        cells = self.try_astar(pose)
        if not cells and P.obstacle_cells() > 0:
            P.set_obstacle_clearance(OBST_INFLATE_TIGHT, tight_walls=True)
            cells = self.try_astar(pose)
        if not cells and P.obstacle_cells() > 0:
            P.clear_obstacles(older_than=self.now() - 10.0)
            P.set_obstacle_clearance(OBST_INFLATE_TIGHT, tight_walls=True)
            cells = self.try_astar(pose)
        P.set_obstacle_clearance(OBST_INFLATE)
        if not cells:
            return False
        self.path = [P.to_world(r, c) for r, c in cells]
        self.path_idx = 0
        self.publish_path()
        return True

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
        v = min(v, 0.8 * dist_goal + 0.08)
        return v, w

    def next_target(self, pose):
        """A ball seen only by the camera gets a closer look first; otherwise the next viewpoint."""
        for colour, f in self.filters.items():
            if f.x is None or f.confirmed() or self.approach_count[colour] >= MAX_APPROACHES:
                continue
            if f.n < 2:
                continue                      # one blob can be noise; the tour may see it again
            last = self.approach_from[colour]
            moved = last is None or math.hypot(f.x[0] - last[0], f.x[1] - last[1]) > APPROACH_MOVED
            tries = sum(1 for _ in self.approach_dirs[colour])
            if moved or tries < 2:
                if f.n_lidar == 0 or f.std() >= CONFIRM_STD:
                    if moved:
                        self.approach_dirs[colour] = []      # new estimate: any direction again
                    self.approach_from[colour] = (float(f.x[0]), float(f.x[1]))
                    self.approach_count[colour] += 1
                    spot = self.approach_spot(f.x, pose, self.approach_dirs[colour], f.P,
                                              self.pattern_models(self.now()))
                    if spot is None:
                        bx, by = f.x
                        d = math.hypot(bx - pose[0], by - pose[1])
                        k = min(1.0, APPROACH_DIST / max(d, 1e-6))
                        spot = (bx + (pose[0] - bx) * k, by + (pose[1] - by) * k,
                                math.atan2(pose[1] - by, pose[0] - bx))
                    self.target = spot[:2]
                    if spot[2] is not None:
                        self.approach_dirs[colour].append(spot[2])
                    self.target_kind = 'approach:' + colour
                    self.get_logger().info('Closer look at the %s ball from (%.2f, %.2f).'
                                           % (colour, self.target[0], self.target[1]))
                    return True
        # skip viewpoints whose floor has been looked at already on the way
        while self.tour and np.mean(self.seen[self.tour[0][2]]) > SKIP_SEEN:
            self.tour.pop(0)
        if not self.tour and self.tour_passes < MAX_TOUR_PASSES:
            # plan over the floor NOT seen yet; LiDAR obstacles (the cricket ball) block
            # the view, so floor hidden behind them becomes a target of its own
            with self.lock:
                blockers = self.view.wall_c | self.view.obstacles()
            self.tour = plan_viewpoints(self.planner, pose[:2], self.get_logger().info,
                                        self.view, self.seen, blockers)
            self.tour_passes += 1
        models = self.pattern_models(self.now())
        while self.tour:
            x, y, self.view_vis = self.tour.pop(0)
            if models and self.in_can_area(x, y, models):
                continue                     # never stop and spin where a moving can passes
            self.target = (x, y)
            self.target_kind = 'view'
            return True
        return False

    def mark_seen(self, pose):
        """After a full spin: floor in line of sight (walls and LiDAR obstacles block it)."""
        r0, c0 = self.view.cell(pose[0], pose[1])
        if 0 <= r0 < self.view.Hc and 0 <= c0 < self.view.Wc:
            with self.lock:
                blockers = self.view.wall_c | self.view.obstacles()
            self.seen[self.view.visible(r0, c0, blockers)] = True
        vis = getattr(self, 'view_vis', None)
        if self.target_kind == 'view' and vis is not None and len(vis):
            if np.mean(self.seen[vis]) < REPLAN_HIDDEN and self.tour_passes < MAX_TOUR_PASSES:
                # floor this viewpoint should have shown is hidden (e.g. behind the cricket
                # ball): plan again now, so the hidden part is visited while we are close
                self.get_logger().info('Part of the floor planned from here is hidden: replanning the tour.')
                self.tour = []
            self.view_vis = None

    def approach_spot(self, ball, pose, used_dirs, cov=None, models=None):
        """A free spot near the ball with a clear view of it (no wall or LiDAR obstacle
        in between, e.g. the cricket ball), not from a direction already tried.
        A camera only estimate is unsure ALONG the line it was seen on (the range),
        so spots looking across that line are preferred: from the side, the new
        bearing crosses the old one at the ball (triangulation).
        Returns (x, y, direction) or None."""
        P = self.planner
        bx, by = ball
        axis, spread = None, 0.0
        if cov is not None:
            w, v = np.linalg.eigh(cov)
            if w[1] > 4.0 * max(w[0], 1e-6):
                axis, spread = v[:, 1], min(0.8, 1.5 * math.sqrt(w[1]))

        def clear_view(px, py, tx, ty):
            d = math.hypot(tx - px, ty - py)
            for t in np.arange(0.0, d - 0.3, P.res):
                qr, qc = P.to_cell(px + t * (tx - px) / d, py + t * (ty - py) / d)
                if not P.inside(qr, qc) or P.occ[qr, qc] or P.hits[qr, qc] >= OBST_HITS:
                    return False
            return True

        best, best_cost = None, float('inf')
        for dist in (APPROACH_DIST, 0.9):
            for k in range(16):
                ang = 2 * math.pi * k / 16
                if any(abs(wrap_angle(ang - u)) < math.radians(60) for u in used_dirs):
                    continue
                px, py = bx + dist * math.cos(ang), by + dist * math.sin(ang)
                r, c = P.to_cell(px, py)
                if not P.inside(r, c) or P.blocked[r, c]:
                    continue
                if models and self.in_can_area(px, py, models):
                    continue                     # not where a moving can passes
                if not clear_view(px, py, bx, by):
                    continue
                cost = math.hypot(px - pose[0], py - pose[1])
                if axis is not None:
                    along = abs(math.cos(ang) * axis[0] + math.sin(ang) * axis[1])
                    cost += 3.0 * along                  # up to 3 m worse when looking along the line
                    for sgn in (1.0, -1.0):              # the ball may be anywhere on that line
                        if not clear_view(px, py, bx + sgn * spread * axis[0], by + sgn * spread * axis[1]):
                            cost += 1.0
                if cost < best_cost:
                    best, best_cost = (px, py, ang), cost
            if best is not None:
                return best
        return None

    def start_spin(self, pose):
        self.spin_turned, self.last_yaw = 0.0, pose[2]
        self.set_state('SCAN')

    # ------------------------------------------------------------ moving cans (as Task 2)
    def init_cross_state(self):
        """State of the timed crossing of learned cans."""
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

    def imu_cb(self, msg):
        a = msg.linear_acceleration
        acc = math.hypot(a.x, a.y)
        now = self.now()
        if acc > SHOVE_ACC and now - self.last_jolt_t > 1.0:
            # shoved: the odom frame no longer matches the world, so every static thing
            # would look like it moved. Start the tracks again (patterns are kept).
            self.last_jolt_t = now
            with self.lock:
                self.tracker.tracks = []
            self.get_logger().warn('Shoved (IMU %.1f m/s^2): moving can tracks reset.' % acc)

    def in_can_area(self, x, y, models):
        """True if (x, y) is where a can passes (closer to its line than its wait clearance)."""
        return any(band_dist(m, np.array([x]), np.array([y]))[0] < m['wclr'] + WAIT_EXTRA for m in models)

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
        with self.lock:
            patterns = [dict(p) for p in self.tracker.patterns]
        for p in patterns:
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
        mo = self.map_odom               # map -> odom (kept by timer_cb)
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
                self.set_state('GO')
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
            self.set_state('GO')                      # the area moved off the path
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
                    self.set_state('GO')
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
            self.set_state('GO')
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
                self.set_state('GO')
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
                    self.set_state('GO')              # something static: normal handling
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
            self.set_state('HOLD' if st is not None else 'GO')
            return
        self.drive(-DODGE_BACK, 0.0)

    def remaining(self, path, idx):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[idx:], path[idx + 1:]))

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.now()
        try:
            t = self.tf_buffer.lookup_transform('map', 'odom', Time(), timeout=Duration(seconds=0.0))
            stamp = Time.from_msg(t.header.stamp).nanoseconds * 1e-9
            if now - stamp < 2.0 or self.map_odom is None:
                self.map_odom = (t.transform.translation.x, t.transform.translation.y,
                                 yaw_from_quat(t.transform.rotation))
                if not self.map_odom_ok:
                    self.get_logger().info('AMCL map -> odom is back.')
                self.map_odom_ok = True
            elif self.map_odom_ok:
                self.map_odom_ok = False
                self.get_logger().warn('AMCL map -> odom is %.1f s old: driving on odometry for now.' % (now - stamp))
        except Exception:
            if self.map_odom is not None and self.map_odom_ok:
                self.map_odom_ok = False
                self.get_logger().warn('AMCL map -> odom missing: driving on odometry for now.')
        pose = self.pose()
        if pose is None:
            # no map pose (AMCL's map -> odom transform missing): STOP, the robot must not
            # keep driving on its last command
            self.drive(0.0, 0.0)
            if now - getattr(self, 'tf_warn_t', -1e9) > 5.0:
                self.tf_warn_t = now
                self.get_logger().warn('No map pose from AMCL (TF map -> base_footprint): stopped, waiting.')
            return

        self.update_rtf(now)
        with self.lock:
            msgs, self.tracker.log = self.tracker.log, []
        for m in msgs:
            self.get_logger().info(m)

        if self.state == 'WAIT':
            if now > 0.0:
                self.t0 = now
                self.start_spin(pose)          # look around first; the tour is planned after
            return

        if self.state != 'DONE':
            if self.all_found():
                self.drive(0.0, 0.0)
                self.get_logger().info('All three balls found in %.1f s.' % (now - self.t0))
                for c, f in self.filters.items():
                    self.get_logger().info('  %s: (%.2f, %.2f)' % (c, f.x[0], f.x[1]))
                self.set_state('DONE')
            elif now - self.t0 > MAX_TIME:
                self.get_logger().warn('Time limit reached.')
                self.set_state('DONE')

        if self.state == 'DONE':
            self.drive(0.0, 0.0)
            self.publish_balls()
            return

        if self.state in ('SCAN', 'LOOK') and now - self.cross_t >= CROSS_CHECK_GAP:
            self.cross_t = now
            models = self.pattern_models(now)
            if models and any(band_dist(m, np.array([pose[0]]), np.array([pose[1]]))[0] < m['wclr']
                              for m in models):
                self.get_logger().info('Standing where a moving can passes: leaving before the spin ends.')
                self.drive(0.0, 0.0)
                self.set_state('NEXT')
                return

        if self.state == 'SCAN':
            self.spin_turned += abs(wrap_angle(pose[2] - self.last_yaw))
            self.last_yaw = pose[2]
            if self.spin_turned >= 2 * math.pi + 0.2:
                self.drive(0.0, 0.0)
                self.mark_seen(pose)
                self.set_state('NEXT')
            else:
                # at least two images for every camera width (59 deg) of turning
                w = max(0.3, min(SCAN_SPEED, 0.5 * IMG_HFOV / max(self.img_dt, 1e-3)))
                self.drive(0.0, w)
            return

        if self.state == 'LOOK':
            # face the ball, then look a little left and right (the estimate may be off),
            # waiting for new images at each heading
            colour = self.target_kind.split(':', 1)[1]
            f = self.filters[colour]
            if f.x is None or f.confirmed() or now - self.state_t > 20.0 or self.look_step >= len(LOOK_OFFSETS):
                self.drive(0.0, 0.0)
                if f.x is not None and not f.confirmed() and self.n_dets[colour] == self.look_dets:
                    # looked right at it and saw nothing: that estimate was wrong
                    self.get_logger().info('No %s ball seen on the closer look: dropping that estimate.' % colour)
                    self.filters[colour] = BallFilter()
                    self.approach_from[colour], self.approach_dirs[colour] = None, []
                self.set_state('NEXT')
                return
            heading = math.atan2(f.x[1] - pose[1], f.x[0] - pose[0]) + LOOK_OFFSETS[self.look_step]
            err = wrap_angle(heading - pose[2])
            if abs(err) > 0.08:
                self.drive(0.0, max(-1.0, min(1.0, 1.5 * err)))
                self.look_start_images = self.n_images
            else:
                self.drive(0.0, 0.0)
                if self.n_images - self.look_start_images >= 2:
                    self.look_step += 1
            return

        if self.state == 'NEXT':
            self.drive(0.0, 0.0)
            if not self.next_target(pose):
                self.get_logger().warn('Search tour finished without finding all balls.')
                self.set_state('DONE')
                return
            self.fails = 0
            self.cleared_for_target = False
            self.planner.trail_block = None
            self.detour_tried = set()
            self.set_state('PLAN')
            return

        if self.state == 'PLAN':
            self.drive(0.0, 0.0)
            if self.plan(pose):
                self.need_replan = False
                self.blocked_since = None
                self.skipped_in_row = 0
                self.progress_pose, self.progress_t = pose, now
                self.set_state('GO')
            else:
                self.fails += 1
                if self.fails >= 2 and not self.cleared_for_target:
                    # boxed in by old LiDAR obstacles? forget them all; real ones are seen again
                    self.get_logger().warn('No path to (%.2f, %.2f): clearing LiDAR obstacles and retrying.'
                                           % self.target)
                    with self.lock:
                        self.planner.clear_obstacles()
                    self.cleared_for_target, self.fails = True, 0
                elif self.fails >= 2:
                    self.get_logger().warn('No path to (%.2f, %.2f), skipping it.' % self.target)
                    self.skipped_in_row += 1
                    if self.skipped_in_row >= 3:
                        # many skips in a row: probably stuck in a corner; back out and turn
                        self.skipped_in_row = 0
                        self.set_state('BACKUP')
                        return
                    self.set_state('NEXT')
            return

        if self.state == 'BACKUP':
            if now - self.state_t > 1.2 or self.rear_min < 0.25:
                self.drive(0.0, 0.0)
                self.set_state('PLAN')
            else:
                self.drive(-0.1, 0.0)
            return

        if self.state == 'HOLD':
            self.hold_step(pose, now)
            return
        if self.state == 'CROSS':
            self.cross_step(pose, now)
            return
        if self.state == 'BACKOUT':
            self.backout_step(pose, now)
            return

        if self.state == 'GO':
            x, y, yaw = pose
            if math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < GOAL_TOL:
                self.drive(0.0, 0.0)
                models = self.pattern_models(now)
                if models and self.in_can_area(x, y, models):
                    self.set_state('NEXT')            # a can passes here: no spin, no look
                elif self.target_kind == 'view':
                    self.start_spin(pose)
                else:
                    self.look_step, self.look_start_images = 0, self.n_images
                    self.look_dets = self.n_dets[self.target_kind.split(':', 1)[1]]
                    self.set_state('LOOK')
                return

            # a learned can's area ahead: go if the whole crossing is clear, else stop at the
            # wait spot outside its area (HOLD) and time the crossing from there (as Task 2)
            cap = self.cross_follow(pose, now)
            if cap == 'done':
                return

            if self.need_replan:
                d = self.planner.blocked_ahead(self.path, self.path_idx, CHECK_AHEAD)
                if d is None:
                    self.need_replan = False
                elif d < NEAR_BLOCK or now - self.last_replan_t > REPLAN_MIN_GAP:
                    self.need_replan = False
                    self.last_replan_t = now
                    if not self.plan(pose):          # replan without stopping
                        self.set_state('PLAN')
                        return

            v, w = self.follow(pose)
            if cap is not None:
                v = min(v, cap)
            if self.front_min < FRONT_STOP and v > 0.0:
                v = 0.0
                if self.blocked_since is None:
                    self.blocked_since = now
                elif now - self.blocked_since > 2.0:
                    with self.lock:
                        self.planner.force_obstacle(*self.front_xy, now)
                    self.get_logger().warn('Front blocked, backing up and replanning.')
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


def main(args=None):
    rclpy.init(args=args)
    task3 = Task3()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(task3)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        task3.drive(0.0, 0.0)
        task3.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
