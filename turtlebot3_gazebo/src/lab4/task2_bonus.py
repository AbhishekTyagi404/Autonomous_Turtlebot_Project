#!/usr/bin/env python3
"""ME 597 Final Project - Task 2 BONUS: A* global path + RRT* local replanning.

Same navigator as task2.py (A* global path on the map, LiDAR obstacle layer,
look-ahead follower, wait for moving obstacles, relocalization). The difference:
when an obstacle that is not on the map blocks the global path, the blocked
stretch is replanned LOCALLY with RRT* (sampling, choose best parent, rewire) in a
window around it, and the RRT* path is joined back onto the global A* path.
A* replanning of the whole path is only the fallback when RRT* finds nothing.
The RRT* tree and path are published on /rrt_tree and /local_plan for RViz.

Builds on the Lab 3 navigator (A* on the inflated map + look-ahead path follower):
  * the map saved in Task 1 (turtlebot3_gazebo/maps/map.yaml) is loaded with a
    relative path and inflated for planning,
  * AMCL (started by navigator.launch.py) gives the robot pose through TF,
  * goals arrive on /move_base_simple/goal (RViz "2D Goal Pose") and are handled
    one after another,
  * LiDAR hits that are not on the map (e.g. trash cans) are added to an obstacle
    layer; when they block the current path, A* replans around them,
  * a LiDAR safety check stops forward motion before a collision.
"""

import heapq
import math
import os
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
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
# RRT* local replanner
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

    def edge_free(self, a, b):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(d / (0.5 * self.P.res)))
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


class ScanMatcher:
    """Finds where a LiDAR scan fits the map best: every candidate pose is scored by the
    share of beam ends that land on a mapped wall (distance field lookup), then the best
    one is polished with Gauss Newton. Same idea as the drone code's ICP odometry, in 2D."""

    def __init__(self, occ, res, ox, oy):
        n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT)
        walls = occ & (n > 1)
        self.res, self.ox, self.oy = res, ox, oy
        self.h, self.w = walls.shape
        self.dist = (cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * res).astype(np.float32)
        self.gx = cv2.Sobel(self.dist, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res)
        self.gy = cv2.Sobel(self.dist, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res)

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

    def search(self, guesses, lx, ly, prior=None):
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
                    score = score - RELOC_PRIOR_W * np.hypot(gx0 + dx - prior[0], gy0 + dy - prior[1])
                i = int(np.argmax(score))
                if score[i] > best[0]:
                    best = (float(score[i]), (gx0 + dx[i], gy0 + dy[i], th))
        if best[1] is None:
            return None
        x, y, th = self.refine(*best[1], lx, ly)
        return x, y, th, self.share(x, y, th, lx, ly)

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
        self.local_pub = self.create_publisher(Path, '/local_plan', 10)
        self.tree_pub = self.create_publisher(Marker, '/rrt_tree', 10)
        self.rrt = RRTStar(self.planner)
        self.rrt_count = 0
        try:
            m_occ, _, m_res, m_ox, m_oy = load_map(RELOC_MAP_NAME)
        except Exception:
            m_occ, m_res, m_ox, m_oy = occ, res, ox, oy
        self.matcher = ScanMatcher(m_occ, m_res, m_ox, m_oy)
        self.last_scan = None            # (stamp msg, ranges, angles) of the newest scan
        self.map_odom = None             # last map -> odom while AMCL was sure
        self.lost_since = None
        self.last_reloc_t = -1e9
        self.resume_state = 'PLAN'

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goals = []                  # queue of (x, y, yaw)
        self.goal = None
        self.path = []
        self.path_idx = 0
        self.state = 'IDLE'              # IDLE, PLAN, WAIT, FOLLOW, YIELD, ALIGN, BACKUP, RELOC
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

        self.timer = self.create_timer(0.1, self.timer_cb)
        self.get_logger().info('Task 2 navigator ready. Waiting for goals.')

    # ------------------------------------------------------------ callbacks
    def goal_cb(self, msg):
        q = msg.pose.orientation
        g = (msg.pose.position.x, msg.pose.position.y, yaw_from_quat(q))
        self.goals.append(g)
        self.get_logger().info('Goal received (%.2f, %.2f, %.0f deg), %d in queue'
                               % (g[0], g[1], math.degrees(g[2]), len(self.goals)))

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

        # whatever is right in front, kept for when the robot gets blocked
        front = valid & (r < FORCE_RANGE) & (np.abs(a) < math.radians(50))
        self.front_xy = (tx + r[front] * np.cos(a[front] + yaw),
                         ty + r[front] * np.sin(a[front] + yaw))

        if self.loc_std > LOC_STD_MAX:
            return
        use = valid & (r < OBST_RANGE)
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

    def track_localization(self, now):
        """Remember map -> odom while AMCL is sure; report True once AMCL looks lost."""
        if not math.isfinite(self.loc_std):
            return False                     # no /amcl_pose yet: nothing to judge
        if self.loc_std < GOOD_STD:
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
        new_pts = densify(local, P.res)
        self.path = new_pts + list(path[j + 1:])
        self.path_idx = 0
        self.publish_path()
        self.publish_local(local)
        new_len = path_length(local)
        if self.rrt.first_cost - new_len > 0.05:
            how = 'first solution %.1f m, rewiring cut it to %.1f m' % (self.rrt.first_cost, new_len)
        else:
            how = 'first solution %.1f m, rewiring found nothing shorter' % self.rrt.first_cost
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

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.now()
        pose = self.pose()
        if pose is None:
            self.drive(0.0, 0.0)          # no map pose: stop, never keep the last command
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

        if self.state == 'IDLE':
            if self.goals:
                self.goal = self.goals.pop(0)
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

        if self.state == 'YIELD':
            # wait for a moving obstacle to clear the old path, or take the detour
            self.drive(0.0, 0.0)
            if not self.planner.path_blocked(self.old_path, self.old_idx, CHECK_AHEAD):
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
