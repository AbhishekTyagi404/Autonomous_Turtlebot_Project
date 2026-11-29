#!/usr/bin/env python3
"""ME 597 Final Project - Task 2: navigation with unmapped obstacles.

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

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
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
SLOW_WINDOW = 3.5        # s; a slower can counts as moving when it keeps going for this long:
SLOW_NET = 0.5           # m moved in a straight run within SLOW_WINDOW (a box seen from a new
                         # side shifts by at most its own size, and not steadily)
SLOW_SPEED = 0.10        # m/s; the slowest moving can handled
MOVING_MEMORY = 3.0      # s a track that has moved still counts as moving (it may turn round)
DANGER_R = 0.75          # m; closest allowed pass between robot centre and a moving group's centre
DODGE_HORIZON = 3.0      # s looked ahead
DODGE_GO = 0.22          # m/s assumed along the path when checking "keep going"
DODGE_BACK = 0.15        # m/s backing away
DODGE_RELAX_AFTER = 6.0  # s of waiting after which a tighter pass is accepted
DANGER_R_TIGHT = 0.55    # m; that tighter pass (contact is at about 0.45 to 0.5 m)
TURN_WINDOW = 1.5        # s of headings a track's turn rate is fitted over
TURN_MAX = 2.0           # rad/s; turn rates above this are noise
TRAIL_TIME = 10.0        # s a moving can's past positions are remembered for planning
TRAIL_TIME_TURN = 60.0   # s for a can that keeps turning (it stays in its area)
T_AREA = 1.0             # m; size of a can's circle area counted around the entry point
ZONE_GATE = 1.0          # m; this close to a turning can's area, enter only with the can in view
TRAIL_R = 0.65           # m; cells this close to a remembered position cost more
TRAIL_COST = 6.0         # extra cost per cell near a can that keeps turning (no gap to wait for)
TRAIL_COST_LANE = 3.0    # extra cost near a can going back and forth (crossing is fine,
                         # driving along its lane is not: it comes from behind faster than us)
LANE_ALONG = 1.6         # m of path inside a lane's area = along it (crossing takes about 1.3 m)
TURNING = 0.3            # rad/s; a track turning steadily faster than this goes round
TRAIL_REPLAN_GAP = 3.0   # s between replans to go round a moving can's area
ZONE_HORIZON_MAX = 12.0  # s; to cross a can's area the check looks until the robot is out of it
AVOID_AFTER = 2          # dodges for the same area within AVOID_WINDOW: plan round it entirely
AVOID_WINDOW = 60.0      # s
AVOID_WAIT = 10.0        # s of one dodge that counts as a failed try as well
AVOID_HOLD = 60.0        # s the area stays blocked for A* once it is
YIELD_CLEAR_TIME = 1.0   # s the old path must stay clear before leaving YIELD

# learned motion patterns of moving cans (lane back and forth, or circle), and timed crossing
PAT_KEEP = 40.0          # s of positions kept per pattern
PAT_FORGET = 300.0       # s unseen before a pattern is dropped
PAT_JOIN = 0.35          # m; a new moving track this close to a pattern's swept line is that can
LANE_RMS = 0.12          # m; spread across the motion axis below this means a lane
LANE_MIN_SPAN = 0.8      # m seen along the axis before a lane is fitted
CIRCLE_R_MAX = 2.5       # m; a circle fit larger than this is a lane
CIRCLE_RES = 0.06        # m; rms distance of the positions from a fitted circle
CIRCLE_COVER = 150       # deg of the circle seen before it counts as learned
CAN_R_DEFAULT = 0.25     # m; can radius until the LiDAR has measured it
ROBOT_R = 0.21           # m; waffle footprint radius
REACT_T = 0.3            # s of timing error allowed for (scan delay, control step, phase error)
CLEAR_EXTRA = 0.10       # m added to every clearance
WAIT_GAP = 0.20          # m between robot and can bodies when the can passes a robot standing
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
BAND_COST_IN = 50.0      # extra A* cost per cell where the robot can not stand (closer than
                         # wclr): the path keeps that stretch short and finds places to wait
BAND_COST = 4.0          # extra A* cost per cell on a learned can's line, falling to 0 at its
                         # clearance + BAND_OUT: the path crosses square on, keeps away from
                         # the line, and has spots outside the area to wait at where it can
BAND_OUT = WAIT_EXTRA + 0.15

# IMU: tilt (hit, or driving onto something low the LiDAR can not see) and jolts
TILT_MAX = math.radians(6)
TILT_TIME = 0.3          # s tilted before it counts
LEVEL_TIME = 1.0         # s level again before relocalizing
TILT_BACK_AFTER = 2.0    # s still tilted: back off (stuck on a low shelf)
TILT_BACK_TIME = 2.0     # s of backing off per try
JOLT_ACC = 15.0          # m/s^2 of sideways or forward acceleration: a likely contact (the
                         # robot's own starts and stops read up to about 9 in Gazebo)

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
        self.trail_mask = np.zeros((self.h, self.w), bool)
        self.trail_extra = np.zeros((self.h, self.w), np.float32)
        self.trail_block = None          # when set: the moving cans' areas are walls for A*
        self.band_extra = np.zeros((self.h, self.w), np.float32)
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

    def set_trail(self, pts):
        """Cells near where moving cans have been cost TRAIL_COST more (not blocked: a can's
        lane may be the only way through). Returns True if the cost map changed."""
        extra = np.zeros((self.h, self.w), np.float32)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(math.ceil(TRAIL_R / self.res)) + 1,) * 2)
        for turning, cost in ((False, TRAIL_COST_LANE), (True, TRAIL_COST)):
            mask = np.zeros((self.h, self.w), np.uint8)
            for x, y, k in pts:
                r, c = self.to_cell(x, y)
                if k == turning and self.inside(r, c):
                    mask[r, c] = 1
            if mask.any():
                extra = np.maximum(extra, cost * cv2.dilate(mask, ker).astype(np.float32))
        mask = extra > 0
        if np.array_equal(extra, self.trail_extra):
            return False
        self.trail_mask, self.trail_extra = mask, extra
        self.cost = (self.base_cost + np.maximum(extra, self.band_extra)).ravel().tolist()
        return True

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
            ys = self.oy + (np.arange(self.h) + 0.5) * self.res
            xs = self.ox + (np.arange(self.w) + 0.5) * self.res
            X, Y = np.meshgrid(xs, ys)
            for m in models:
                d = band_dist(m, X, Y)
                e = BAND_COST * np.clip(1.0 - d / (m['clr'] + BAND_OUT), 0.0, 1.0)
                e = e + BAND_COST_IN * (d < m['wclr'] + WAIT_EXTRA)
                extra = np.maximum(extra, e.astype(np.float32))
        self.band_extra = extra
        self.cost = (self.base_cost + np.maximum(self.trail_extra, extra)).ravel().tolist()
        return True

    def zone_exit(self, path, start_idx, length=6.0, turning_only=False):
        """Along the path ahead: (distance to the first cell in a moving can's area, distance
        to where the path leaves it again), or None if the path does not enter one."""
        travelled, enter = 0.0, None
        for i in range(start_idx, len(path)):
            if i > start_idx:
                travelled += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                if travelled > length:
                    break
            r, c = self.to_cell(*path[i])
            inside = self.inside(r, c) and (self.trail_extra[r, c] >= TRAIL_COST if turning_only
                                            else self.trail_mask[r, c])
            if inside and enter is None:
                enter = travelled
            elif not inside and enter is not None:
                return enter, travelled
        return None if enter is None else (enter, travelled)

    def on_trail(self, path, start_idx, length):
        """True if the next `length` m of path go through the area of a can that keeps
        turning, or run along a lane can's area for more than LANE_ALONG m (just crossing
        a lane is fine: that is timed by DODGE)."""
        travelled, along = 0.0, 0.0
        for i in range(start_idx, len(path)):
            step = 0.0
            if i > start_idx:
                step = math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                travelled += step
                if travelled > length:
                    break
            r, c = self.to_cell(*path[i])
            if self.inside(r, c):
                if self.trail_extra[r, c] >= TRAIL_COST:
                    return True
                if self.trail_extra[r, c] > 0:
                    along += step
                    if along > LANE_ALONG:
                        return True
        return False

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


class ScanMatcher:
    """Finds where a LiDAR scan fits the map best: every candidate pose is scored by the
    share of beam ends that land on a mapped wall (distance field lookup), then the best
    one is polished with Gauss Newton. Same idea as the drone code's ICP odometry, in 2D."""

    def __init__(self, occ, res, ox, oy, free=None):
        n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT)
        walls = occ & (n > 1)
        self.res, self.ox, self.oy = res, ox, oy
        self.h, self.w = walls.shape
        self.dist = (cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * res).astype(np.float32)
        self.gx = cv2.Sobel(self.dist, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res)
        self.gy = cv2.Sobel(self.dist, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res)
        # places the robot can stand, for the whole map search (free, 0.2 m from walls)
        self.places = np.zeros((0, 2))
        self.global_second = 0.0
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
        for sc, x, y, th in cands:                 # distinct places only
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
        self.global_second = others[0] if others else 0.0
        if others and best[3] - others[0] < GLOBAL_MARGIN:
            return None
        return best

    def refine(self, x, y, th, lx, ly):
        for it in range(15):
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
        self.old_trails = []        # trails of tracks no longer seen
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

    def update(self, xs, ys, t, sx=None, sy=None):
        """xs, ys: new beam ends in odom, in beam order. Returns a mask of the beam ends that
        belong to moving tracks (kept out of the static obstacle layer)."""
        moving_mask = np.zeros(len(xs), dtype=bool)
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
                tr['tm'] = t + float(ht.mean())      # the fitted velocity belongs here
                self.fit_turn(tr, t)
            sp = math.hypot(tr['vx'], tr['vy'])
            hl = tr.setdefault('hl', [])
            hl.append((t, cx, cy))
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
                tr['trail'].append((t, cx, cy, abs(tr['w']) > TURNING))
                self.feed(tr, t, wids[best])
            tr['trail'] = [q for q in tr['trail']
                           if t - q[0] < (TRAIL_TIME_TURN if q[3] else TRAIL_TIME)]
        for j, (cx, cy) in enumerate(cents):
            if j not in used:
                self.tracks.append({'x': cx, 'y': cy, 'vx': 0.0, 'vy': 0.0, 't': t, 'n': 1,
                                    'id': self.next_id, 'smax': 0.0, 'ux': 1.0, 'uy': 0.0,
                                    'mt': -1e9, 'hist': [(t, cx, cy)], 'hd': [], 'w': 0.0,
                                    'tm': t, 'trail': []})
                self.next_id += 1
        # a track no longer seen is dropped, but its trail is kept for planning
        for tr in self.tracks:
            if t - tr['t'] >= TRACK_FORGET and tr['trail']:
                self.old_trails.append(tr['trail'])
            if t - tr['t'] >= TRACK_FORGET and tr.get('pid') is not None:
                p = self.pattern(tr['pid'])
                if p is not None and p['tid'] == tr['id']:
                    p['lost'] = (tr['t'], tr['x'], tr['y'], p['dir'])   # out of view
                    p['tid'] = None
        self.patterns = [p for p in self.patterns if t - p['seen'] < PAT_FORGET]
        self.old_trails = [[q for q in tr if t - q[0] < (TRAIL_TIME_TURN if q[3] else TRAIL_TIME)]
                           for tr in self.old_trails]
        self.old_trails = [tr for tr in self.old_trails if tr]
        self.tracks = [tr for tr in self.tracks if t - tr['t'] < TRACK_FORGET]
        return moving_mask

    @staticmethod
    def fit_turn(tr, t):
        """Turn rate = slope of the heading over the last TURN_WINDOW s (a can going round
        a circle turns steadily; one going back and forth turns 0, then flips)."""
        sp = math.hypot(tr['vx'], tr['vy'])
        if sp < SLOW_SPEED or (tr['smax'] > 0 and sp < 0.7 * tr['smax']):
            tr['hd'], tr['w'] = [], 0.0               # slow or turning round: no steady turn
            return
        hd = tr['hd']
        a = math.atan2(tr['vy'], tr['vx'])
        if hd:
            a = hd[-1][1] + wrap_angle(a - hd[-1][1])  # unwrap
        hd.append((tr['tm'], a))
        while hd and t - hd[0][0] > TURN_WINDOW:
            hd.pop(0)
        if len(hd) >= 3 and hd[-1][0] - hd[0][0] >= 0.6:
            ht = np.array([q[0] for q in hd])
            ha = np.array([q[1] for q in hd])
            tc = ht - ht.mean()
            w = float((tc * (ha - ha.mean())).sum() / (tc * tc).sum())
            tr['w'] = max(-TURN_MAX, min(TURN_MAX, w))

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
        lo = [self.lane_s(p, q[1], q[2])[0] for q in p['revs'] if q[3] < 0][-3:]
        hi = [self.lane_s(p, q[1], q[2])[0] for q in p['revs'] if q[3] > 0][-3:]
        s = [self.lane_s(p, q[1], q[2])[0] for q in p['pts']] + lo + hi
        return (float(np.mean(lo)) if lo else None, float(np.mean(hi)) if hi else None,
                min(s), max(s))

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

    def feed(self, tr, t, wid):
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
                self.infer_reversal(p, tr, t)
            p['lost'] = None
            tr['pid'] = p['id']
        p['tid'], p['seen'] = tr['id'], t
        p['pts'].append((t, tr['x'], tr['y']))
        while p['pts'] and t - p['pts'][0][0] > PAT_KEEP:
            p['pts'].pop(0)
        # size: the widest view of the can (the visible arc is close to its diameter)
        p['wids'] = (p['wids'] + [wid])[-50:]
        p['r'] = min(0.45, max(0.10, float(np.percentile(p['wids'], 90)) / 2.0 + 0.03))
        p['vs'] = (p.get('vs', []) + [tr['smax']])[-50:]
        p['v'] = float(np.median(p['vs']))
        kind, fit = self.classify(p)
        if kind == 'circle':
            self.feed_circle(p, tr, t, fit)
        elif kind == 'lane':
            self.feed_lane(p, tr, t)
        if (p['kind'] is None or p['last'] is None) and len(p['pts']) >= 8 and \
                t - p.get('diag_t', -1e9) > 3.0:
            p['diag_t'] = t                          # why a moving can has no pattern yet
            n, span, lrms, R, res = p.get('diag', (len(p['pts']), 0.0, 0.0, 0.0, 0.0))
            self.log.append('Can %d moving (%.2f m/s) but no pattern yet: %d positions, %.2f m '
                            'long, spread %.3f m, circle fit R %.2f rms %.3f.'
                            % (p['id'], p['v'], n, span, lrms, R, res))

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
        if abs(vs) < 0.6 * p['v']:
            return                                   # slowing at an end: direction unclear
        d = 1 if vs > 0 else -1
        if p['dir'] and d != p['dir'] and was == 'lane':
            # turned round: the turning point is the furthest point of the last few seconds
            rec = [q_ for q_ in p['pts'] if t - q_[0] < 4.0]
            ss = [self.lane_s(p, q_[1], q_[2])[0] for q_ in rec]
            k = int(np.argmax(ss)) if p['dir'] > 0 else int(np.argmin(ss))
            p['revs'] = (p['revs'] + [(rec[k][0], rec[k][1], rec[k][2], p['dir'], False)])[-10:]
            self.check_learned(p, t)
        p['dir'] = d
        p['last'] = (t, tr['x'], tr['y'], d)

    def infer_reversal(self, p, tr, t):
        """The can left the view going one way and came back the other way: it turned
        round out of view. Equal time out and back gives where (the far end)."""
        lt, lx, ly, ld = p['lost']
        u = p['u']
        vs = tr['vx'] * u[0] + tr['vy'] * u[1]
        if not ld or abs(vs) < 0.6 * p['v'] or (1 if vs > 0 else -1) != -ld or t - lt > 30.0:
            return
        s_exit = self.lane_s(p, lx, ly)[0]
        s_enter = self.lane_s(p, tr['x'], tr['y'])[0]
        s_far = (s_exit + s_enter + ld * p['v'] * (t - lt)) / 2.0
        if (ld > 0 and s_far < max(s_exit, s_enter) - 0.2) or \
                (ld < 0 and s_far > min(s_exit, s_enter) + 0.2):
            return
        xf, yf = p['o'][0] + s_far * u[0], p['o'][1] + s_far * u[1]
        p['revs'] = (p['revs'] + [(lt + abs(s_far - s_exit) / max(p['v'], 0.05), xf, yf, ld, True)])[-10:]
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
                            '%.1f s, radius %.2f m.' % (p['id'], a[0], a[1], b[0], b[1], p['v'],
                                                        2 * (hi - lo) / max(p['v'], 0.05), p['r']))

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
        if float(np.ptp(Q @ evec[:, 1])) < LANE_MIN_SPAN:
            return p['kind'], None
        lane_rms = math.sqrt(max(float(ev[0]), 0.0))
        p['diag'] = (len(P), float(np.ptp(Q @ evec[:, 1])), lane_rms, 0.0, 0.0)
        A = np.column_stack((Q[:, 0], Q[:, 1], np.ones(len(Q))))
        sol = np.linalg.lstsq(A, -(Q ** 2).sum(axis=1), rcond=None)[0]
        cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
        R2 = cx * cx + cy * cy - sol[2]
        fit = None
        if R2 > 0:
            R = math.sqrt(R2)
            res = float(np.sqrt(((np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - R) ** 2).mean()))
            fit = (float(cx + m[0]), float(cy + m[1]), R, res)
            p['diag'] = p['diag'][:3] + (R, res)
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
        p['last'] = (t, math.atan2(tr['y'] - cy, tr['x'] - cx))
        ang = np.degrees(np.arctan2([q[2] - cy for q in p['pts']], [q[1] - cx for q in p['pts']]))
        cover = 10 * len(set((ang // 10).astype(int).tolist()))
        if not p['learned'] and cover >= CIRCLE_COVER and len(p['pts']) >= 15:
            p['learned'] = True
            self.log.append('Learned can %d: circle centre (%.2f, %.2f), radius %.2f m, %.2f rad/s, '
                            'size %.2f m.' % (p['id'], p['c'][0], p['c'][1], p['R'], p['w'], p['r']))

    def pattern_tracks(self):
        """Ids of tracks that belong to a fitted pattern (handled by the timed crossing)."""
        return {p['tid'] for p in self.patterns
                if p['kind'] is not None and p['last'] is not None and p['tid'] is not None}

    def trails(self):
        """Remembered positions of moving cans (odom), for the planner: (x, y, turning).
        A trail counts as turning when most of it was recorded while turning."""
        out = []
        for trail in [tr['trail'] for tr in self.tracks] + self.old_trails:
            if trail:
                turning = sum(q[3] for q in trail) > 0.5 * len(trail)
                out += [(q[1], q[2], turning) for q in trail]
        return out

    @staticmethod
    def is_moving(tr, t):
        return tr['smax'] > SLOW_SPEED and t - tr['mt'] < MOVING_MEMORY

    def moving(self, t):
        """Moving tracks as straight line motions from time t: [(x, y, vx, vy, id)] in odom.
        A track going steadily gives one line. A track slowing down or turning round (the
        cans go back and forth) gives two: its lane direction both ways at its top speed."""
        out = []
        for tr in self.tracks:
            if not self.is_moving(tr, t):
                continue
            sp = math.hypot(tr['vx'], tr['vy'])
            if sp >= 0.7 * tr['smax']:
                # the fitted velocity is from the middle of the window: turn it to now
                a = math.atan2(tr['vy'], tr['vx']) + tr['w'] * (tr['t'] - tr['tm'])
                o = (tr['x'], tr['y'], sp * math.cos(a), sp * math.sin(a), tr['id'], tr['w'])
                out.append(at_time(o, max(0.0, t - tr['t'])))
            else:
                vx, vy = tr['smax'] * tr['ux'], tr['smax'] * tr['uy']
                out.append((tr['x'], tr['y'], vx, vy, tr['id'], 0.0))
                out.append((tr['x'], tr['y'], -vx, -vy, tr['id'], 0.0))
        return out


def predict(o, t):
    """Where obstacle o = (x, y, vx, vy, id, turn rate) is after t s: constant speed and
    constant turn rate (a straight line when the turn rate is 0)."""
    x, y, vx, vy, w = o[0], o[1], o[2], o[3], o[5]
    if abs(w) < 1e-3:
        return x + vx * t, y + vy * t
    s, a = math.hypot(vx, vy), math.atan2(vy, vx)
    return (x + s / w * (math.sin(a + w * t) - math.sin(a)),
            y - s / w * (math.cos(a + w * t) - math.cos(a)))


def at_time(o, t):
    """Obstacle o moved on by t s (position and heading)."""
    x, y = predict(o, t)
    a = math.atan2(o[3], o[2]) + o[5] * t
    s = math.hypot(o[2], o[3])
    return (x, y, s * math.cos(a), s * math.sin(a), o[4], o[5])


def closest_pass(robot_xy, obstacles, horizon=DODGE_HORIZON, step=0.1, t0=0.0):
    """Smallest distance over the next `horizon` s between the robot (robot_xy(t) gives its
    position) and any predicted obstacle [(x, y, vx, vy, id, turn rate)]."""
    best = float('inf')
    for k in range(int(round(t0 / step)), int(horizon / step) + 1):
        t = k * step
        rx, ry = robot_xy(t)
        for o in obstacles:
            ox_, oy_ = predict(o, t)
            best = min(best, math.hypot(ox_ - rx, oy_ - ry))
    return best


def choose_dodge(pose, path, idx, obstacles, rear_free, danger_r=DANGER_R,
                 horizon=DODGE_HORIZON, in_zone=False):
    """'go' if following the path stays clear of every moving obstacle; otherwise the safest
    of stopping, backing away and going on. Returns (action, closest pass of that action)."""
    x, y, yaw = pose
    pts = path[idx:] if path else [(x, y)]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def along(t):
        s = DODGE_GO * t
        for i in range(1, len(pts)):
            if cum[i] >= s:
                f = (s - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-9)
                return (pts[i - 1][0] + f * (pts[i][0] - pts[i - 1][0]),
                        pts[i - 1][1] + f * (pts[i][1] - pts[i - 1][1]))
        return pts[-1]

    if closest_pass(along, obstacles, horizon) >= danger_r:
        return 'go', danger_r
    # options compared on the future (from 0.5 s): the next moment is about the same for all
    T0 = 0.5
    go = closest_pass(along, obstacles, t0=T0)
    stop = closest_pass(lambda t: (x, y), obstacles, t0=T0)
    back = -1.0
    if rear_free:
        back = closest_pass(
            lambda t: (x - DODGE_BACK * t * math.cos(yaw), y - DODGE_BACK * t * math.sin(yaw)),
            obstacles, t0=T0)
    if go >= danger_r and go >= max(stop, back) - 0.05:
        return 'go', go                         # leaving its way: keep going
    if in_zone and rear_free:
        return 'back', back                     # never wait inside the area a can sweeps
    if stop >= danger_r:
        return 'stop', stop
    return max([('go', go), ('stop', stop), ('back', back)], key=lambda o: o[1])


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


def band_dist(m, xs, ys):
    """Distance from points to the line or circle a can sweeps (its centre's path)."""
    if m['kind'] == 'lane':
        (ax, ay), (bx, by) = m['a'], m['b']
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
        cx, cy = pat_predict(m, now + ts)
        d = np.hypot(rx - cx[None, :], ry - cy[None, :]) - m['clr']
        d[band_dist(m, rx, ry) >= m['wclr']] = np.inf   # far enough from the line whenever
        d[~live] = np.inf
        out = np.minimum(out, d.min(axis=1))
    return out


def traj_margin(xs, ys, ts, models, now):
    """Smallest (distance - clearance) to the learned cans along a robot trajectory."""
    best = np.inf
    for m in models:
        cx, cy = pat_predict(m, now + ts)
        d = np.hypot(xs - cx, ys - cy) - m['clr']
        d[band_dist(m, xs, ys) >= m['wclr']] = np.inf
        best = min(best, float(d.min()))
    return best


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
        self.dodge_action = None
        self.clear_since = None
        self.lost_note_t = -1e9
        self.trail_t = -1e9              # last trail cost update
        self.trail_replan_t = -1e9
        self.dodge_starts = []           # times dodges started (failed tries to get past)
        self.avoid_until = -1e9          # moving cans' areas blocked for A* until then

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goals = []                  # queue of (x, y, yaw)
        self.goal = None
        self.path = []
        self.path_idx = 0
        # IDLE, PLAN, WAIT, FOLLOW, YIELD, DODGE, ALIGN, BACKUP, RELOC,
        # HOLD (wait spot before a learned can's area), CROSS, BACKOUT, TILT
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

        self.init_cross_state()
        self.create_subscription(Imu, '/imu', self.imu_cb, 10)
        self.timer = self.create_timer(0.1, self.timer_cb)
        self.get_logger().info('Task 2 navigator ready. Waiting for goals.')

    def init_cross_state(self):
        """State of the timed crossing of learned cans and of the IMU checks."""
        self.cross_t = -1e9              # last crossing check while waiting
        self.cross_note = ''             # last waiting message (printed when it changes)
        self.cross_count = 0
        self.cross_in = False
        self.hold_learned_t = None
        self.hold_gap = CROSS_CHECK_GAP
        self.tilt = 0.0                  # rad, from /imu (0 if there is no IMU)
        self.tilt_since = None
        self.level_since = None
        self.tilt_pose = None
        self.tilt_backed = False
        self.resume_tilt = 'IDLE'
        self.jolts = 0
        self.last_jolt_t = -1e9

    # ------------------------------------------------------------ callbacks
    def goal_cb(self, msg):
        q = msg.pose.orientation
        g = (msg.pose.position.x, msg.pose.position.y, yaw_from_quat(q))
        self.goals.append(g)
        self.get_logger().info('Goal received (%.2f, %.2f, %.0f deg), %d in queue'
                               % (g[0], g[1], math.degrees(g[2]), len(self.goals)))

    def imu_cb(self, msg):
        q = msg.orientation
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        self.tilt = max(abs(roll), abs(pitch))
        a = msg.linear_acceleration
        acc = math.hypot(a.x, a.y)
        now = self.now()
        if acc > JOLT_ACC and now - self.last_jolt_t > 1.0:
            self.last_jolt_t = now
            self.jolts += 1
            self.get_logger().warn('IMU jolt %.1f m/s^2: likely contact (%d so far).' % (acc, self.jolts))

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
                                     oy_ + r[idx] * np.sin(a[idx] + oyaw), self.now(), ox_, oy_)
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
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', Time(),
                                                timeout=Duration(seconds=0.0))
        except Exception:
            return None
        p = t.transform.translation
        return p.x, p.y, yaw_from_quat(t.transform.rotation)

    def lookup(self, target, source, stamp=None):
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

    def moving_obstacles(self, now):
        """Moving tracks in the map frame: [(x, y, vx, vy, id)]."""
        mine = self.tracker.pattern_tracks()      # cans with a learned pattern are timed instead
        tracks = [o for o in self.tracker.moving(now) if o[4] not in mine]
        if not tracks:
            return []
        mo = self.lookup('map', 'odom')
        if mo is None:
            return []
        c, s = math.cos(mo[2]), math.sin(mo[2])
        return [(mo[0] + c * x - s * y, mo[1] + s * x + c * y, c * vx - s * vy, s * vx + c * vy, i, w)
                for x, y, vx, vy, i, w in tracks]

    def update_trail(self, now):
        """Hand the remembered positions of moving cans (in map) to the planner as extra cost."""
        pts = self.tracker.trails()
        mo = self.lookup('map', 'odom') if pts else None
        if mo is None:
            pts = []
        else:
            c, s = math.cos(mo[2]), math.sin(mo[2])
            pts = [(mo[0] + c * x - s * y, mo[1] + s * x + c * y, k) for x, y, k in pts]
        return self.planner.set_trail(pts)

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
        pats = [p for p in self.tracker.patterns if p['kind'] is not None and p['last'] is not None]
        if not pats:
            return []
        mo = self.lookup('map', 'odom')
        if mo is None:
            return []
        c, s = math.cos(mo[2]), math.sin(mo[2])

        def tf(x, y):
            return mo[0] + c * x - s * y, mo[1] + s * x + c * y
        out = []
        for p in pats:
            m = {'id': p['id'], 'kind': p['kind'], 'v': p['v'], 'r': p['r'], 'learned': p['learned']}
            m['clr'] = p['r'] + ROBOT_R + p['v'] * REACT_T + CLEAR_EXTRA
            m['wclr'] = min(m['clr'], p['r'] + ROBOT_R + WAIT_GAP)
            if p['kind'] == 'lane':
                lo, hi, smin, smax = self.tracker.lane_ends(p)
                ox_, oy_ = tf(*p['o'])
                ux, uy = c * p['u'][0] - s * p['u'][1], s * p['u'][0] + c * p['u'][1]
                if lo is None:
                    lo = smin - max(0.0, self.wall_along(ox_ + smin * ux, oy_ + smin * uy, -ux, -uy) - p['r'])
                if hi is None:
                    hi = smax + max(0.0, self.wall_along(ox_ + smax * ux, oy_ + smax * uy, ux, uy) - p['r'])
                t0, lx, ly, d = p['last']
                m['a'] = (ox_ + lo * ux, oy_ + lo * uy)
                m['b'] = (ox_ + hi * ux, oy_ + hi * uy)
                m['L'] = max(hi - lo, 0.05)
                m['last'] = (t0, self.tracker.lane_s(p, lx, ly)[0] - lo, d)
                m['period'] = 2 * m['L'] / max(p['v'], 0.05)
            else:
                m['c'], m['R'], m['w'] = tf(*p['c']), p['R'], p['w']
                m['t0'], m['th0'] = p['last'][0], p['last'][1] + mo[2]
                m['period'] = 2 * math.pi / max(abs(p['w']), 0.05)
            # not seen for a long time: the timing may have drifted, look again first
            if now - p['seen'] > max(20.0, 2.0 * m['period']):
                m['learned'] = False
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
        lo = cross_margins(pts, cum, s_exit, inv, now, taus, CROSS_V_LO, self.turn_delay(pose, pts) + 0.3)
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
        self.cross_count += 1
        self.get_logger().info('Crossing the area of can %s now (%s, margin %+.2f m over clearance '
                               '%s m).' % ('/'.join(str(m['id']) for m in inv), why, margin,
                                           '/'.join('%.2f' % m['clr'] for m in inv)))
        self.cross_note = ''
        self.cross_in = False
        self.cross_t = -1e9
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
        if s_wait < 0.08:
            self.drive(0.0, 0.0)
            self.set_state('HOLD')
            self.cross_t = -1e9
            self.hold_learned_t = None
            return 'done'
        return max(0.05, 0.8 * s_wait)

    def inside_decide(self, pose, st, now):
        """The robot stands where the can passes (it showed up late, its pattern changed, or
        the path changed): finish the crossing or back out, whichever passes further away."""
        inv = st[4]
        go = float(self.go_margins(pose, st, now, [0.0])[0])
        back = self.back_margin(pose, inv, now) if self.rear_min > 0.35 else -np.inf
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
        tight = -min(m['clr'] - m['wclr'] for m in inv)     # passes at least WAIT_GAP apart
        if mg[0] >= best - 0.05 and (mg[0] >= tight or now - self.hold_learned_t > 1.5 * period
                                     or waited > TAKE_BEST_AFTER):
            if mg[0] < tight:
                self.get_logger().warn('No safe window for can %s: taking the best one there is '
                                       '(margin %+.2f m).' % (ids, float(mg[0])))
            self.start_cross('tight window' if mg[0] >= tight else 'best window', inv, float(mg[0]))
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
                self.get_logger().info('Out of the can\'s area.')
                self.progress_pose, self.progress_t = pose, now
                self.set_state('FOLLOW')
                return
        v, w = self.follow(pose)
        if self.front_min < FRONT_STOP:
            fx, fy = self.front_xy
            near = fx.size and float(self.matcher.sample(fx, fy)[0].max()) < 2 * RELOC_HIT
            if near:
                v = min(v, 0.08)     # only a mapped wall beside the path (a door post): creep on
            else:
                v = 0.0
                if now - self.state_t > 25.0:
                    self.set_state('FOLLOW')              # something static: normal handling
                    return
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
        if self.relocalize(now):
            self.resume_state = 'PLAN'
            self.set_state('RELOC')
        else:
            self.set_state('PLAN' if self.goal is not None and self.resume_tilt != 'IDLE' else 'IDLE')
        return True

    def dodge_args(self, pose, path, idx):
        """Horizon and 'inside an area' flag for choose_dodge. When the path ahead crosses
        a can's area, look until the robot is out of it again (crossing a 1.3 m circle
        takes 8 to 12 s; 3 s would say go when the crossing can not be finished)."""
        P = self.planner
        r, c = P.to_cell(pose[0], pose[1])
        in_zone = bool(P.inside(r, c) and P.trail_extra[r, c] >= TRAIL_COST)   # turning cans only
        horizon = DODGE_HORIZON
        z = P.zone_exit(path, idx, turning_only=True)
        if z is not None:
            horizon = min(ZONE_HORIZON_MAX, max(DODGE_HORIZON, (z[1] + 0.3) / DODGE_GO))
        return horizon, in_zone

    def gate_closed(self, pose, path, idx, movers):
        """True when the path is about to enter the area of a can that keeps turning while
        that can is out of view (behind a wall it can come round the corner at any time)."""
        z = self.planner.zone_exit(path, idx, turning_only=True)
        if z is None or z[0] > ZONE_GATE:
            return False
        ex, ey = self.point_along(path, idx, z[0])
        for m in self.pattern_models(self.now()):
            if band_dist(m, np.array([ex]), np.array([ey]))[0] < m['clr'] + 1.0:
                return False             # that can has a pattern: the crossing is timed
        if not movers:
            return True
        # in view if a moving track is within 1.5 m of the area's entry along the path
        ex, ey = self.point_along(path, idx, z[0])
        return all(math.hypot(o[0] - ex, o[1] - ey) > 1.5 + T_AREA for o in movers)

    @staticmethod
    def point_along(path, idx, dist):
        s = 0.0
        for i in range(idx + 1, len(path)):
            s += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            if s >= dist:
                return path[i]
        return path[-1]

    def start_dodge(self, act, dmin, movers):
        self.drive(0.0, 0.0)
        self.dodge_action = None
        now = self.now()
        self.dodge_starts = [t for t in self.dodge_starts if now - t < AVOID_WINDOW] + [now]
        self.set_state('DODGE')
        self.log_dodge(act, dmin, movers)

    def try_avoid(self, pose, now, why):
        """After repeated failed tries: treat every moving can's observed area as a wall and
        plan round it. If there is no such way, go back to waiting for a gap."""
        P = self.planner
        if not P.trail_mask.any():
            return False
        P.trail_block = P.trail_mask.copy()
        old_path, old_idx = self.path, self.path_idx
        ok = self.plan(pose)
        if ok:
            self.avoid_until = now + AVOID_HOLD
            self.get_logger().warn('%s: planned round the whole area the can was seen in '
                                   '(%.1f m).' % (why, self.remaining(self.path, 0)))
        else:
            P.trail_block = None
            self.path, self.path_idx = old_path, old_idx
            self.get_logger().warn('%s, but there is no way round its area: waiting outside it '
                                   'for a gap.' % why)
        self.dodge_starts = []
        return ok

    def log_dodge(self, act, dmin, movers):
        self.dodge_action = act
        if not movers or movers[0][4] == -1:
            self.get_logger().info('Waiting at the edge of the area of a can going round '
                                   'until it is in view.')
            return
        m = max(movers, key=lambda o: math.hypot(o[2], o[3]))
        what = {'stop': 'waiting for it to pass', 'back': 'backing away (out of its area)',
                'go': 'going on (the safest choice)'}[act]
        self.get_logger().info('Moving obstacle at (%.2f, %.2f), %.2f m/s, turning %.2f rad/s, on a '
                               'collision course: %s (closest pass %.2f m).'
                               % (m[0], m[1], math.hypot(m[2], m[3]), m[5], what, min(dmin, 9.99)))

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
            self.get_logger().warn(
                'No free cell near the %s: robot (%.2f, %.2f), goal (%.2f, %.2f), '
                'AMCL std %.2f m. Check the robot is localized (LiDAR matches walls).'
                % ('robot' if start is None else 'goal', pose[0], pose[1],
                   self.goal[0], self.goal[1], self.loc_std))
            return [], start, goal
        cells = P.astar(start, goal)
        if not cells:
            self.get_logger().warn(
                'A* found no path: robot (%.2f, %.2f), goal (%.2f, %.2f), AMCL std %.2f m.'
                % (pose[0], pose[1], self.goal[0], self.goal[1], self.loc_std))
        return cells, start, goal

    def remaining(self, path, idx):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[idx:], path[idx + 1:]))

    def replan_on_the_move(self, pose, now, block_dist):
        """Replan without stopping. Returns True if the state changed (caller returns).

        If the only way round is a long detour and the block is close, wait for it
        (moving obstacles usually pass in a few seconds).
        """
        self.last_replan_t = now
        old_path, old_idx = self.path, self.path_idx
        old_len = self.remaining(old_path, old_idx)
        self.get_logger().info('Obstacle on the path %.1f m ahead, replanning.' % block_dist)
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

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.now()
        pose = self.pose()
        if pose is None:
            self.drive(0.0, 0.0)          # no map pose: stop, never keep the last command
            return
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
            if self.relocalize(now):
                self.resume_state = 'PLAN'
                self.set_state('RELOC')
                return
        if self.state != 'IDLE' and self.fit_lost(now):
            # the scan does not fit the map: the pose is wrong, so driving on it is blind
            if now - self.lost_note_t > 5.0:
                self.get_logger().warn('Scan does not fit the map here (%.0f%% of beams on walls, '
                                       'AMCL std %.2f m): stopped, relocalizing.'
                                       % (100 * self.fit, self.loc_std))
                self.lost_note_t = now
            if now - self.last_reloc_t > RELOC_GAP_LOST and self.relocalize(now):
                self.resume_state = 'PLAN'
                self.set_state('RELOC')
                return
            self.drive(0.0, 0.4)            # a slow turn shows the matcher a new view
            return

        if self.state == 'IDLE':
            if self.goals:
                self.goal = self.goals.pop(0)
                self.dodge_starts = []
                self.planner.trail_block = None
                self.goal_t0 = now
                self.fails = 0
                self.cleared_all = False
                self.set_state('PLAN')
            return

        if self.state == 'PLAN':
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
            return

        if self.state == 'WAIT':
            self.drive(0.0, 0.0)
            if now - self.state_t > 1.0:
                self.set_state('PLAN')
            return

        if self.state == 'BACKUP':
            if now - self.state_t > 1.2 or self.rear_min < 0.25:
                self.drive(0.0, 0.0)
                self.set_state('PLAN')
            else:
                self.drive(-0.1, 0.0)
            return

        if self.state == 'FOLLOW':
            x, y, yaw = pose
            # path end = the goal, or the closest free point if the goal is inside inflation
            if math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < GOAL_TOL:
                self.drive(0.0, 0.0)
                self.set_state('ALIGN')
                return

            # a moving can's area ahead: replan once in a while so A* can go round it
            if now - self.trail_t > 1.0:
                self.trail_t = now
                self.update_trail(now)
            if (now - self.trail_replan_t > TRAIL_REPLAN_GAP and
                    self.planner.on_trail(self.path, self.path_idx, CHECK_AHEAD)):
                self.trail_replan_t = now
                old_path, old_idx = self.path, self.path_idx
                old_len = self.remaining(old_path, old_idx)
                if self.plan(pose):
                    if abs(self.remaining(self.path, 0) - old_len) > 0.2:
                        self.get_logger().info('Path ahead goes through a moving can\'s area: '
                                               'replanned (%.1f m, was %.1f m).'
                                               % (self.remaining(self.path, 0), old_len))
                    self.set_state('FOLLOW')
                else:
                    self.path, self.path_idx = old_path, old_idx

            # a learned can's area ahead: go if the whole crossing is clear, else stop at
            # the wait spot outside its area (HOLD) and time the crossing from there
            cap = self.cross_follow(pose, now)
            if cap == 'done':
                return

            # a moving obstacle on a collision course: wait or back away until it has passed
            if self.planner.trail_block is not None and now > self.avoid_until:
                self.planner.trail_block = None          # areas may have moved: soft again
            movers = self.moving_obstacles(now)
            if self.gate_closed(pose, self.path, self.path_idx, movers):
                self.start_dodge('stop', 0.0, [])
                return
            if movers:
                hz, inz = self.dodge_args(pose, self.path, self.path_idx)
                act, dmin = choose_dodge(pose, self.path, self.path_idx, movers,
                                         self.rear_min > 0.35, DANGER_R, hz, inz)
                if act != 'go':
                    self.start_dodge(act, dmin, movers)
                    if len(self.dodge_starts) >= AVOID_AFTER:
                        if self.try_avoid(pose, now, 'Moving can in the way %d times'
                                          % len(self.dodge_starts)):
                            self.set_state('FOLLOW')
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
                        if self.relocalize(now):
                            self.resume_state = 'BACKUP'
                            self.set_state('RELOC')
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

        if self.state == 'DODGE':
            movers = self.moving_obstacles(now)
            r_need = DANGER_R_TIGHT if now - self.state_t > DODGE_RELAX_AFTER else DANGER_R
            hz, inz = self.dodge_args(pose, self.path, self.path_idx)
            act, dmin = ('go', float('inf')) if not movers else choose_dodge(
                pose, self.path, self.path_idx, movers, self.rear_min > 0.35, r_need, hz, inz)
            if act == 'go' and self.gate_closed(pose, self.path, self.path_idx, movers):
                act, dmin = 'stop', 0.0
            if act != 'go' and now - self.state_t > AVOID_WAIT:
                if self.try_avoid(pose, now, 'Waited %.0f s for a moving can' % (now - self.state_t)):
                    self.dodge_action = None
                    self.progress_pose, self.progress_t = pose, now
                    self.set_state('FOLLOW')
                    return
                self.state_t = now - DODGE_RELAX_AFTER     # keep the tight pass, count again
            if act == 'go':
                self.get_logger().info('Moving obstacle clear of the path (closest pass %.2f m), '
                                       'continuing.' % min(dmin, 9.99))
                self.dodge_action = None
                self.blocked_since = None
                self.progress_pose, self.progress_t = pose, now
                self.set_state('FOLLOW')
                return
            if act != self.dodge_action:
                self.log_dodge(act, dmin, movers)
            if act == 'back':
                self.drive(-DODGE_BACK, 0.0)
            elif act == 'stop':
                v, w = self.follow(pose)                # face the path while waiting
                self.drive(0.0, w if abs(w) > 0.3 else 0.0)
            else:                                        # going on is the least bad
                v, w = self.follow(pose)
                self.drive(v if self.front_min > FRONT_STOP else 0.0, w)
            return

        if self.state == 'YIELD':
            # wait for a moving obstacle to clear the old path, or take the detour
            movers = self.moving_obstacles(now)
            if movers:
                act, dmin = choose_dodge(pose, self.old_path, self.old_idx, movers, self.rear_min > 0.35)
                if act == 'back':
                    self.path, self.path_idx = self.old_path, self.old_idx
                    self.start_dodge(act, dmin, movers)
                    return
            self.drive(0.0, 0.0)
            if self.planner.path_blocked(self.old_path, self.old_idx, CHECK_AHEAD):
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
            return

        if self.state == 'ALIGN':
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
