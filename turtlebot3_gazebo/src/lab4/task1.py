#!/usr/bin/env python3
"""ME 597 Final Project - Task 1: autonomous mapping by frontier exploration.

slam_toolbox publishes a live occupancy grid on /map (-1 unknown, 0 free,
100 occupied). This node repeatedly:
  1. finds frontiers: known-free cells that touch unknown cells,
  2. groups them into clusters and scores each by path length and size,
  3. plans a path to the best one on the inflated grid (graph search, as in Lab 3),
  4. follows the path with a look-ahead follower (as in Lab 3),
until no reachable frontiers are left or the time limit is hit.

A LiDAR safety check stops forward motion near obstacles, and a stuck detector
backs the robot up and blacklists goals it cannot reach.
"""

import heapq
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.time import Time
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


# ---------------------------------------------------------------- tunables
PLAN_RES = 0.10          # planning grid resolution (m); /map is 0.05, we downsample 2x
INFLATE = 0.20           # hard clearance from walls for the robot centre (m)
SOFT_ZONE = 0.45         # walls closer than this make cells more expensive (m)
SOFT_WEIGHT = 4.0        # how much more expensive cells right next to the hard zone are
MIN_FRONTIER = 4         # smallest frontier cluster worth visiting (planning cells)
SMALL_FRONTIER = 12      # clusters below this are scraps: never worth a long trip
SMALL_MAX_PATH = 4.0     # m; scraps further than this are not worth the trip
STICK_BONUS = 1.0        # m; the current goal wins unless another is clearly better
UNKNOWN_COST = 3.0       # unknown cells may be crossed, but cost this much more than free ones
BLACKLIST_R = 0.5        # goals within this distance of a blacklisted point are skipped (m)
MIN_GOAL_DIST = 0.6      # prefer goals at least this far from the robot (m)
GAIN_RADIUS = 1.0        # unknown space within this radius of a goal counts as its gain (m)
GAIN_WEIGHT = 3.0        # metres of extra path worth trading for a goal surrounded by unknown

MAX_LIN = 0.26           # m/s  (waffle max is 0.26)
MAX_ANG = 1.8            # rad/s  (waffle max is 1.82)
LOOKAHEAD = 0.35         # m
ROTATE_IN_PLACE = math.radians(60)
GOAL_TOL = 0.25          # m
FRONT_STOP = 0.30        # m, measured from the LiDAR
FRONT_HALF_ANGLE = math.radians(35)

STUCK_TIME = 4.0         # s of commanded motion with no progress = stuck
BLOCKED_TIME = 2.0       # s with the front blocked = give up on this path
REPLAN_PERIOD = 6.0      # s, re-check the goal choice at most this often
MAX_TIME = 310.0         # s (sim time); 10 min for both worlds: the house ends by itself near 260 s
DONE_CHECKS = 3          # consecutive "no frontier" results before declaring done
SPIN_SPEED = 1.5         # rad/s for full turns (waffle max is 1.82)

MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
         (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def grow(img, steps, through):
    """Dilate `img` one cell at a time (4 neighbours), only into cells of `through`: a frontier
    then never reaches across a wall into the room next door."""
    k = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(steps):
        img = np.where(through, cv2.dilate(img, k), img)
    return img


def disc(r):
    """Circular structuring element of radius r cells."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


class PlanGrid:
    """/map downsampled to PLAN_RES and prepared for planning (row 0 = bottom of map)."""

    def __init__(self, msg):
        info = msg.info
        w, h, res = info.width, info.height, info.resolution
        raw = np.asarray(msg.data, dtype=np.int16).reshape(h, w)

        occ = raw >= 65
        # single isolated occupied cells are SLAM noise and can close a doorway once inflated
        n = cv2.filter2D(occ.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT)
        occ &= n > 1
        unknown = raw < 0
        free = (raw >= 0) & ~occ

        # downsample by k: a coarse cell is occupied if any fine cell is, unknown if all are
        k = max(1, int(round(PLAN_RES / res)))
        H, W = int(math.ceil(h / k)), int(math.ceil(w / k))

        def pad(a, val):
            out = np.full((H * k, W * k), val, dtype=bool)
            out[:h, :w] = a
            return out.reshape(H, k, W, k)

        self.occ = pad(occ, False).any(axis=(1, 3))
        self.unknown = pad(unknown, True).all(axis=(1, 3)) & ~self.occ
        self.free = pad(free, False).any(axis=(1, 3)) & ~self.occ

        self.h, self.w = H, W
        self.res = res * k
        self.ox, self.oy = info.origin.position.x, info.origin.position.y
        self.known_area = float(np.count_nonzero(~unknown)) * res * res

        # robot centre may be in free or unknown cells outside the hard inflation zone.
        # Crossing unknown space lets it get into rooms the LiDAR has only seen as thin rays;
        # the LiDAR safety stop and replanning on every map update handle walls found there.
        r_hard = int(math.ceil(INFLATE / self.res))
        near_wall = cv2.dilate(self.occ.astype(np.uint8), disc(r_hard)).astype(bool)
        self.trav = (self.free | self.unknown) & ~near_wall

        # extra cost close to walls keeps paths in the middle of corridors and doorways
        d = cv2.distanceTransform((~self.occ).astype(np.uint8), cv2.DIST_L2, 3) * self.res
        soft = np.clip((SOFT_ZONE - d) / max(SOFT_ZONE - INFLATE, 1e-3), 0.0, 1.0)
        self.cost = 1.0 + SOFT_WEIGHT * soft
        self.cost[self.unknown] *= UNKNOWN_COST

    def to_cell(self, x, y):
        return int((y - self.oy) // self.res), int((x - self.ox) // self.res)

    def to_world(self, r, c):
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def nearest_trav(self, r, c, max_r=6):
        """Closest traversable cell, for when the robot sits inside the inflation zone."""
        if self.inside(r, c) and self.trav[r, c]:
            return r, c
        r0, r1 = max(0, r - max_r), min(self.h, r + max_r + 1)
        c0, c1 = max(0, c - max_r), min(self.w, c + max_r + 1)
        cand = np.argwhere(self.trav[r0:r1, c0:c1])
        if cand.size == 0:
            return None
        cand += (r0, c0)
        i = np.argmin((cand[:, 0] - r) ** 2 + (cand[:, 1] - c) ** 2)
        return int(cand[i, 0]), int(cand[i, 1])


def dijkstra(grid, start):
    """Cost-to-go from start to every reachable cell (graph search over the grid).

    A* with no single goal: we need distances to all frontier candidates at once,
    so the heuristic is zero. Uses flat Python lists because numpy scalar indexing
    is slow inside a tight loop.
    """
    h, w = grid.h, grid.w
    trav = grid.trav.ravel().tolist()
    cost = grid.cost.ravel().tolist()
    INF = float('inf')
    dist = [INF] * (h * w)
    parent = [-1] * (h * w)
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
            if not trav[j]:
                continue
            if dr and dc and (not trav[r * w + nc] or not trav[nr * w + c]):
                continue        # don't cut diagonally past a wall corner
            nd = d + step * cost[j]
            if nd < dist[j]:
                dist[j] = nd
                parent[j] = i
                heapq.heappush(heap, (nd, j))
    return np.array(dist).reshape(h, w), parent


class Task1(Node):
    """Environment mapping task: frontier exploration on slam_toolbox's live /map."""

    def __init__(self):
        super().__init__('task1_node')

        map_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.grid = None
        self.map_new = False
        self.front_min = float('inf')
        self.rear_min = float('inf')
        self.left_space = 0.0
        self.right_space = 0.0
        self.scan_masks = None

        self.state = 'WAIT'          # WAIT, SPIN, PLAN, FOLLOW, BACKUP, TURN, DONE
        self.state_t = None
        self.t0 = None
        self.path = []               # list of (x, y) world points
        self.path_idx = 0
        self.goal = None
        self.blacklist = []
        self.no_frontier_count = 0
        self.retried = False
        self.last_plan_t = None
        self.blocked_since = None
        self.progress_pose = None
        self.progress_t = None
        self.turn_dir = 1.0
        self.spin_start_yaw = None
        self.spin_turned = 0.0
        self.last_yaw = None

        self.timer = self.create_timer(0.1, self.timer_cb)
        self.get_logger().info('Task 1 frontier explorer started.')

    # ------------------------------------------------------------ callbacks
    def map_cb(self, msg):
        self.grid = PlanGrid(msg)
        self.map_new = True

    def scan_cb(self, msg):
        if self.scan_masks is None:
            a = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
            a = np.arctan2(np.sin(a), np.cos(a))
            self.scan_masks = {
                'front': np.abs(a) < FRONT_HALF_ANGLE,
                'rear': np.abs(a) > math.pi - math.radians(35),
                'left': (a > math.radians(30)) & (a < math.radians(150)),
                'right': (a < -math.radians(30)) & (a > -math.radians(150)),
            }
        r = np.asarray(msg.ranges, dtype=np.float32)
        r = np.where(np.isfinite(r) & (r > 0.0), r, msg.range_max)
        if len(r) != len(self.scan_masks['front']):
            self.scan_masks = None
            return
        self.front_min = float(r[self.scan_masks['front']].min())
        self.rear_min = float(r[self.scan_masks['rear']].min())
        self.left_space = float(np.median(r[self.scan_masks['left']]))
        self.right_space = float(np.median(r[self.scan_masks['right']]))

    # ------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', Time(),
                                                timeout=Duration(seconds=0.0))
        except Exception:
            return None
        p, q = t.transform.translation, t.transform.rotation
        return p.x, p.y, yaw_from_quat(q)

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

    def blacklisted(self, x, y):
        return any(math.hypot(x - bx, y - by) < BLACKLIST_R for bx, by in self.blacklist)

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def goal_still_frontier(self):
        """True if unknown space is still next to the current goal."""
        g = self.grid
        if self.goal is None or g is None:
            return False
        r, c = g.to_cell(*self.goal)
        r0, r1 = max(0, r - 3), min(g.h, r + 4)
        c0, c1 = max(0, c - 3), min(g.w, c + 4)
        return bool(g.unknown[r0:r1, c0:c1].any())

    # ------------------------------------------------------------ planning
    def plan(self, pose):
        """Pick the best frontier and plan a path to it. Returns True on success."""
        g = self.grid
        t_start = self.now()
        start = g.nearest_trav(*g.to_cell(pose[0], pose[1]))
        if start is None:
            self.get_logger().warn('Robot is not near any traversable cell.')
            return False

        dist, parent = dijkstra(g, start)
        reach = np.isfinite(dist)

        # the LiDAR cannot see within ~0.2 m of itself, so there is always a small unknown
        # patch under the robot; it is not a frontier
        unknown = g.unknown.copy()
        r0, c0 = g.to_cell(pose[0], pose[1])
        k = int(math.ceil(0.35 / g.res))
        unknown[max(0, r0 - k):r0 + k + 1, max(0, c0 - k):c0 + k + 1] = False

        # frontier = known-free cell with an unknown 8-neighbour
        unk_near = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        frontier = g.free & unk_near
        # join frontier pieces less than ~0.2 m apart, then drop clusters too small to matter
        joined = grow(frontier.astype(np.uint8), 2, ~g.occ)
        n, labels = cv2.connectedComponents(joined, connectivity=8)
        sizes = np.bincount(labels[frontier], minlength=n)
        big = sizes >= MIN_FRONTIER
        big[0] = False

        # candidate goals: reachable known-free cells within ~0.3 m of a big frontier cluster
        # (frontier cells themselves may lie in the inflation zone)
        # (grown around walls, not through them: a frontier seen through a thin wall gave a
        # goal on the wrong side of it, then a long trip back round to the door)
        lab_img = grow(labels.astype(np.float32), 3, ~g.occ).astype(np.int32)
        cand = reach & g.free & big[lab_img]
        rr, cc = np.nonzero(cand)
        if rr.size == 0:
            return False

        # score = path length - weight * fraction of unknown space around the goal
        kr = int(round(GAIN_RADIUS / g.res))
        gain = cv2.boxFilter(unknown.astype(np.float32), -1, (2 * kr + 1, 2 * kr + 1),
                             normalize=True, borderType=cv2.BORDER_CONSTANT)
        path_len = dist[rr, cc] * g.res
        score = path_len - GAIN_WEIGHT * gain[rr, cc]
        wx = g.ox + (cc + 0.5) * g.res
        wy = g.oy + (rr + 0.5) * g.res
        d_robot = np.hypot(wx - pose[0], wy - pose[1])
        score[d_robot < MIN_GOAL_DIST] += 5.0       # very close goals only as a last resort
        # scraps (a few cells at a wall corner) add almost no area: never drive across the
        # house for one (a penalty that leaves them for later was tried: more driving)
        small = sizes[lab_img[rr, cc]] < SMALL_FRONTIER
        score[small & (path_len > SMALL_MAX_PATH)] = np.inf
        # keep the current goal unless another is clearly better (no back and forth)
        cur_goal = getattr(self, 'goal', None)
        if cur_goal is not None:
            score[np.hypot(wx - cur_goal[0], wy - cur_goal[1]) < 0.5] -= STICK_BONUS
        score[d_robot < 0.4] = np.inf               # already there

        best = None
        for i in np.argsort(score):
            if not np.isfinite(score[i]):
                break
            if self.blacklisted(wx[i], wy[i]):
                continue
            gr, gc = int(rr[i]), int(cc[i])
            best = (gr, gc, int(sizes[lab_img[gr, gc]]), float(path_len[i]))
            break
        if best is None:
            return False

        gr, gc, size, path_len = best
        cells = []
        j = gr * g.w + gc
        while j != -1:
            cells.append(divmod(j, g.w))
            j = parent[j]
        cells.reverse()
        self.path = [g.to_world(r, c) for r, c in cells]
        self.path_idx = 0
        self.goal = self.path[-1]
        self.last_plan_t = self.now()
        self.publish_path()
        self.get_logger().info(
            'Goal (%.2f, %.2f): frontier of %d cells, path %.1f m, planned in %.2f s, '
            'mapped %.1f m^2, %d s elapsed'
            % (self.goal[0], self.goal[1], size, path_len, self.now() - t_start,
               g.known_area, int(self.now() - self.t0)))
        return True

    # ------------------------------------------------------------ follower
    def follow(self, pose):
        """Look-ahead path follower from Lab 3. Returns (v, w)."""
        x, y, yaw = pose
        n = len(self.path)
        best, best_d = self.path_idx, float('inf')
        for i in range(self.path_idx, min(n, self.path_idx + 15)):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best, best_d = i, d
        self.path_idx = best
        idx = self.path_idx
        while idx < n - 1 and math.hypot(self.path[idx][0] - x, self.path[idx][1] - y) < LOOKAHEAD:
            idx += 1
        tx, ty = self.path[idx]
        err = wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        w = max(-MAX_ANG, min(MAX_ANG, 1.8 * err))
        if abs(err) > ROTATE_IN_PLACE:
            return 0.0, w
        dist_goal = math.hypot(self.path[-1][0] - x, self.path[-1][1] - y)
        v = MAX_LIN * math.cos(err)
        v = max(0.0, min(v, 0.8 * dist_goal + 0.08))   # slow down a little near the goal
        return v, w

    def replan_on_the_move(self, pose, now):
        """Pick the next frontier without stopping the robot.

        Returns True if a new path was found (keep driving). Otherwise hands over
        to the PLAN state, which handles "no frontier left", and returns False.
        """
        if self.plan(pose):
            self.no_frontier_count = 0
            self.progress_pose, self.progress_t = pose, now
            self.blocked_since = None
            return True
        self.set_state('PLAN')
        return False

    def start_spin(self, pose):
        self.spin_turned, self.last_yaw = 0.0, pose[2]
        self.set_state('SPIN')

    def start_recovery(self, reason):
        self.get_logger().warn('Recovery (%s); blacklisting goal.' % reason)
        if self.goal is not None:
            self.blacklist.append(self.goal)
        self.goal = None
        self.path = []
        self.turn_dir = 1.0 if self.left_space >= self.right_space else -1.0
        self.set_state('BACKUP' if self.rear_min > 0.30 else 'TURN')

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.now()
        pose = self.pose()

        if self.state == 'WAIT':
            if pose is not None and self.grid is not None and now > 0.0:
                self.t0 = now
                self.start_spin(pose)
            return
        if pose is None:
            self.drive(0.0, 0.0)          # no map pose: stop, never keep the last command
            return

        if self.state != 'DONE' and now - self.t0 > MAX_TIME:
            self.get_logger().info('Time limit reached.')
            self.drive(0.0, 0.0)
            self.set_state('DONE')

        if self.state == 'DONE':
            self.drive(0.0, 0.0)
            return

        if self.state == 'SPIN':
            # one full turn at the start so SLAM sees all around the robot
            self.spin_turned += abs(wrap_angle(pose[2] - self.last_yaw))
            self.last_yaw = pose[2]
            if self.spin_turned >= 2 * math.pi:
                self.drive(0.0, 0.0)
                self.set_state('PLAN')
            else:
                self.drive(0.0, SPIN_SPEED)
            return

        if self.state == 'BACKUP':
            if now - self.state_t > 1.5 or self.rear_min < 0.25:
                self.set_state('TURN')
            else:
                self.drive(-0.12, 0.0)
            return

        if self.state == 'TURN':
            if now - self.state_t > 1.5:
                self.drive(0.0, 0.0)
                self.set_state('PLAN')
            else:
                self.drive(0.0, 0.9 * self.turn_dir)
            return

        if self.state == 'PLAN':
            self.drive(0.0, 0.0)
            if self.grid is None:
                return
            self.map_new = False
            if self.plan(pose):
                self.no_frontier_count = 0
                self.progress_pose, self.progress_t = pose, now
                self.blocked_since = None
                self.set_state('FOLLOW')
            else:
                self.no_frontier_count += 1
                self.get_logger().info('No reachable frontier (%d/%d).'
                                       % (self.no_frontier_count, DONE_CHECKS))
                if self.no_frontier_count >= DONE_CHECKS:
                    self.get_logger().info(
                        'Exploration complete: %.1f m^2 mapped in %d s. Save the map now.'
                        % (self.grid.known_area, int(now - self.t0)))
                    self.set_state('DONE')
                elif self.blacklist and not self.retried:
                    # goals skipped earlier may be reachable from here: retry at once, no spin
                    self.get_logger().info('Clearing blacklist and retrying once.')
                    self.blacklist, self.retried = [], True
                    self.set_state('PLAN')
                else:
                    # one fast full turn so the LiDAR sees everything around, then check again
                    self.start_spin(pose)
            return

        if self.state == 'FOLLOW':
            x, y, _ = pose
            if math.hypot(self.goal[0] - x, self.goal[1] - y) < GOAL_TOL:
                self.blacklist.append(self.goal)    # been here; the LiDAR has seen it
                if not self.replan_on_the_move(pose, now):
                    return

            # new map: if the goal is explored already, or it is time to re-check, replan
            if self.map_new:
                self.map_new = False
                if not self.goal_still_frontier() or now - self.last_plan_t > REPLAN_PERIOD:
                    if not self.replan_on_the_move(pose, now):
                        return

            v, w = self.follow(pose)

            # LiDAR safety: no forward motion with something right in front
            if self.front_min < FRONT_STOP and v > 0.0:
                v = 0.0
                if self.blocked_since is None:
                    self.blocked_since = now
                elif now - self.blocked_since > BLOCKED_TIME:
                    self.start_recovery('front blocked')
                    return
            else:
                self.blocked_since = None

            # stuck detection: told to move but hardly moved
            moved = math.hypot(x - self.progress_pose[0], y - self.progress_pose[1])
            turned = abs(wrap_angle(pose[2] - self.progress_pose[2]))
            if moved > 0.10 or turned > 0.5:
                self.progress_pose, self.progress_t = pose, now
            elif now - self.progress_t > STUCK_TIME:
                self.start_recovery('no progress')
                return

            self.drive(v, w)


def main(args=None):
    rclpy.init(args=args)
    task1 = Task1()
    try:
        rclpy.spin(task1)
    except KeyboardInterrupt:
        pass
    finally:
        task1.drive(0.0, 0.0)
        task1.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
