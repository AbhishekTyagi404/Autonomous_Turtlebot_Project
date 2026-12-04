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
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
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
MAX_TIME = 540.0         # s; give up after this long

# ---------------------------------------------------------------- tunables: perception
CAM_X, CAM_Y = 0.069, -0.047   # camera_rgb_frame in base_footprint (URDF), used if TF is missing
IMG_HFOV = 1.02974       # rad (Gazebo camera)
PROC_WIDTH = 640         # images are shrunk to this width before processing
BALL_RADIUS = 0.15       # m
BALL_SLICE_R = 0.15      # m; radius of the ball where the LiDAR plane cuts it (centre z 0.11, LiDAR z 0.13)
FIT_R_MIN, FIT_R_MAX = 0.10, 0.20   # m; a LiDAR circle fit this size is a ball (cricket ball cut is 0.22)
FIT_RMS_MAX = 0.015      # m; LiDAR points must lie this close to the fitted circle
ON_RAY = 0.08            # m; a LiDAR object (fit centre, mean of its points) must be this close to the camera ray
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
        self.cost = (1.0 + SOFT_WEIGHT * soft).ravel().tolist()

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

    def astar(self, start, goal):
        """A* with Euclidean heuristic (Lab 3), flat lists for speed. Returns cells or []."""
        h, w = self.h, self.w
        blocked = self.blocked.ravel().tolist()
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
        side = rel_x * u[1] - rel_y * u[0]              # signed distance from the camera ray
        perp = np.abs(side)
        sel = (along > 0.15) & (along < VIEW_RANGE) & (perp < 0.22)
        if static_dist is not None and sel.any():
            sel[sel] = static_dist(scan_xy[0][sel], scan_xy[1][sel]) > STATIC_GAP
        centre, ball_shaped = None, False
        if sel.any():
            # only the FIRST object along the ray can be trusted: if something stands in
            # front of the ball (e.g. the cricket ball), the LiDAR is not used and the
            # robot later looks again from a spot with a clear view
            a0 = along[sel].min()
            clus = sel & (along < a0 + 0.30)
            xs, ys = scan_xy[0][clus], scan_xy[1][clus]
            # the ball is ON the camera ray; something in front that the ray only grazes (the
            # cricket ball beside a partly hidden ball) has its points off to one side: then
            # the LiDAR is not used (camera only, wide noise, and a closer look later)
            if abs(float(np.mean(side[clus]))) <= ON_RAY:
                if len(xs) >= 5:
                    fit = fit_circle(xs, ys)
                    if fit is not None and FIT_R_MIN < fit[2] < FIT_R_MAX:
                        rms = math.sqrt(float(np.mean((np.hypot(xs - fit[0], ys - fit[1]) - fit[2]) ** 2)))
                        ahead = (fit[0] - cx0) * u[0] + (fit[1] - cy0) * u[1]
                        off = abs((fit[0] - cx0) * u[1] - (fit[1] - cy0) * u[0])
                        if rms < FIT_RMS_MAX and ahead > a0 and off < ON_RAY:
                            centre, ball_shaped = np.array([fit[0], fit[1]]), True
                if centre is None:
                    centre = np.array([cx0, cy0]) + (a0 + BALL_SLICE_R) * u
        if centre is not None:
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
        if self.x is None or (lidar and self.n_lidar == 0):
            # the first LiDAR fix replaces an estimate made from the camera alone: camera
            # sightings from one side share the same range error, so many of them still
            # look precise while sitting 0.2 to 0.3 m off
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
    lengths. The robot finishes one part of the house (a room at its door) before the
    next one and never drives past a room it still has to come back to."""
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


def plan_viewpoints(planner, start_xy, log=None, grid=None, seen=None, blockers=None):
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

    # the set is chosen greedily (most new floor per second); the visit order is then the
    # shortest route through it
    order = order_tour(reach, (sr, sc), [cands[i] for i in chosen])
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
        self.lock = threading.Lock()         # guards the planner's obstacle layer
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
        near = (r[use] < OBST_RANGE)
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
        if target == 'map' and source != 'odom' and self.map_odom is not None:
            # the LATEST map -> odom from AMCL with odometry at `stamp`: AMCL publishes only
            # about 1 to 2 times a second on a loaded machine (Piazza @57), and a direct map
            # lookup then returns a pose up to seconds old; odometry is never stale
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

    def publish_balls(self, final=False):
        """Confirmed balls; at the end (final) also the best estimate of a ball seen but not
        confirmed, since an estimate scores better than nothing on the topic."""
        for colour, f in self.filters.items():
            if f.x is None or not (f.confirmed() or final):
                continue
            if final and not f.confirmed() and colour not in self.announced:
                self.announced.add(colour)
                self.get_logger().warn('%s ball NOT confirmed: publishing the best estimate (%.2f, %.2f), '
                                       'std %.2f m, %d sightings.' % (colour.upper(), f.x[0], f.x[1],
                                                                      f.std(), f.n))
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
                    spot = self.approach_spot(f.x, pose, self.approach_dirs[colour], f.P)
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
        if self.tour:
            x, y, self.view_vis = self.tour.pop(0)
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

    def approach_spot(self, ball, pose, used_dirs, cov=None):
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
                self.get_logger().info('Search finished. The robot stays still and keeps publishing '
                                       'the ball positions; press Ctrl+C to end the node.')
                self.set_state('DONE')
            elif now - self.t0 > MAX_TIME:
                self.get_logger().warn('Time limit reached.')
                self.set_state('DONE')

        if self.state == 'DONE':
            self.drive(0.0, 0.0)
            self.publish_balls(final=True)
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

        if self.state == 'GO':
            x, y, yaw = pose
            if math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < GOAL_TOL:
                self.drive(0.0, 0.0)
                if self.target_kind == 'view':
                    self.start_spin(pose)
                else:
                    self.look_step, self.look_start_images = 0, self.n_images
                    self.look_dets = self.n_dets[self.target_kind.split(':', 1)[1]]
                    self.set_state('LOOK')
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
