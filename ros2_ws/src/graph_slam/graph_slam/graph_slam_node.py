#!/usr/bin/env python3
import json, math, time
from collections import deque
import numpy as np
import gtsam
from gtsam.symbol_shorthand import X
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped, TransformStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_p2(p):
    return gtsam.Pose2(float(p[0]), float(p[1]), float(p[2]))


def icp(src, dst, init, tree=None, iters=40, max_d=0.15, start_d=0.5):
    """Allinea src su dst. Ritorna T=(x,y,th) pose di src nel frame dst, rmse, frazione inlier.
    La soglia di accoppiamento scende da start_d a max_d (coarse-to-fine)."""
    if tree is None:
        tree = cKDTree(dst)
    x, y, th = init
    rmse, frac = 1e9, 0.0
    for k in range(iters):
        md = max(max_d, start_d - 0.04 * k)
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        sp = src @ R.T + np.array([x, y])
        d, idx = tree.query(sp, distance_upper_bound=md)
        m = np.isfinite(d)
        if m.sum() < 20:
            return (x, y, th), 1e9, 0.0
        a, b = sp[m], dst[idx[m]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        U, _, Vt = np.linalg.svd(H)
        Rd = Vt.T @ U.T
        if np.linalg.det(Rd) < 0:
            Vt[1] *= -1
            Rd = Vt.T @ U.T
        td = cb - Rd @ ca
        dth = math.atan2(Rd[1, 0], Rd[0, 0])
        x, y = (Rd @ np.array([x, y]) + td).tolist()
        th = wrap(th + dth)
        rmse = float(np.sqrt(np.mean(d[m] ** 2)))
        frac = float(m.mean())
        if md <= max_d and np.linalg.norm(td) < 1e-4 and abs(dth) < 1e-4:
            break
    return (x, y, th), rmse, frac


class GraphSlam(Node):
    def __init__(self):
        super().__init__(
            'graph_slam',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        P = self.declare_parameter
        P('odom_frame', 'odom'); P('map_frame', 'map'); P('base_frame', 'base_footprint')
        P('lidar_x', -0.032)
        P('kf_dist', 0.20); P('kf_angle', 0.25)
        P('scan_step', 2); P('max_range', 3.5)
        P('edge_mode', 'icp')            # odom | icp
        P('noise_enable', False); P('noise_seed', 42)
        P('a1', 0.02); P('a2', 0.02); P('a3', 0.02); P('a4', 0.01)
        P('icp_max_d', 0.15)
        P('icp_max_rmse', 0.08); P('icp_min_frac', 0.5)
        P('icp_max_jump', 0.08); P('icp_max_dth', 0.10)
        P('lc_enable', True)
        P('lc_radius', 0.8); P('lc_radius_growth', 0.05)
        P('lc_gap', 20); P('lc_every', 3); P('lc_ncand', 3)
        P('lc_max_rmse', 0.04); P('lc_min_frac', 0.6)
        P('lc_max_jump', 1.0); P('lc_max_dth', 0.5)
        P('lc_max_trans', 0.5)
        P('map_res', 0.05); P('map_size', 20.0); P('map_period', 3.0)
        g = lambda n: self.get_parameter(n).value
        self.g = g
        self.rng = np.random.default_rng(g('noise_seed'))

        self.isam = gtsam.ISAM2(gtsam.ISAM2Params())
        self.est = {}
        self.odom_kf = []
        self.scans = []
        self.trees = []
        self.edges = []                  # (i, j, tipo)
        self.dist = [0.0]
        self.hist = deque(maxlen=600)    # (t, x, y, th)
        self.odom_stamp = None
        self.T_mo = gtsam.Pose2()
        self.n_lc = 0
        self.rej = {'nocand': 0, 'rmse': 0, 'frac': 0, 'jump': 0, 'dist': 0, 'ridond': 0}
        self.last_icp = (0.0, 0.0)
        self.last_lc = None
        self.step_ms = 0.0
        self.have_odom = False

        self.tfb = TransformBroadcaster(self)
        self.create_subscription(Odometry, '/odom', self.cb_odom, 50)
        self.create_subscription(LaserScan, '/scan', self.cb_scan, qos_profile_sensor_data)
        self.pub_path = self.create_publisher(Path, '/slam/path', 1)
        self.pub_opath = self.create_publisher(Path, '/slam/odom_path', 1)
        self.pub_graph = self.create_publisher(MarkerArray, '/slam/graph', 1)
        self.pub_status = self.create_publisher(String, '/slam/status', 10)
        self.pub_map = self.create_publisher(
            OccupancyGrid, '/map',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.05, self.pub_tf)
        self.create_timer(1.0, self.pub_debug)
        self.create_timer(g('map_period'), self.pub_occ)
        self.get_logger().info('graph_slam avviato (use_sim_time=%s)' %
                               self.get_parameter('use_sim_time').value)

    # ---------- odometria ----------
    def cb_odom(self, m):
        p = m.pose.pose
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.hist.append((t, p.position.x, p.position.y, yaw_from_q(p.orientation)))
        self.odom_stamp = m.header.stamp
        self.have_odom = True

    def odom_at(self, t):
        h = list(self.hist)
        if t >= h[-1][0]:
            q = h[-1]; return gtsam.Pose2(q[1], q[2], q[3])
        for a, b in zip(h, h[1:]):
            if a[0] <= t <= b[0]:
                u = (t - a[0]) / max(b[0] - a[0], 1e-9)
                return gtsam.Pose2(a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]),
                                   wrap(a[3] + u * wrap(b[3] - a[3])))
        q = h[0]; return gtsam.Pose2(q[1], q[2], q[3])

    def noisy_rel(self, rel):
        if not self.g('noise_enable'):
            return rel
        a1, a2, a3, a4 = (self.g(k) for k in ('a1', 'a2', 'a3', 'a4'))
        dx, dy = rel.x(), rel.y()
        t = math.hypot(dx, dy)
        r1 = math.atan2(dy, dx) if t > 1e-3 else 0.0
        r2 = wrap(rel.theta() - r1)
        s = lambda v: self.rng.normal(0, math.sqrt(max(v, 1e-12)))
        r1n = r1 - s(a1 * r1 ** 2 + a2 * t ** 2)
        tn = t - s(a3 * t ** 2 + a4 * (r1 ** 2 + r2 ** 2))
        r2n = r2 - s(a1 * r2 ** 2 + a2 * t ** 2)
        return gtsam.Pose2(tn * math.cos(r1n), tn * math.sin(r1n), wrap(r1n + r2n))

    # ---------- scan ----------
    def scan_to_pts(self, m):
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > max(m.range_min, 0.12)) & (r < min(m.range_max, self.g('max_range')))
        r, a = r[ok][::self.g('scan_step')], a[ok][::self.g('scan_step')]
        return np.c_[r * np.cos(a) + self.g('lidar_x'), r * np.sin(a)]

    def cb_scan(self, m):
        if not self.have_odom:
            return
        t0 = time.time()
        pts = self.scan_to_pts(m)
        if len(pts) < 30:
            return
        ts = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        O = self.odom_at(ts)
        if not self.odom_kf:
            self.add_first(O, pts)
            return
        Ok = to_p2(self.odom_kf[-1])
        rel_clean = Ok.between(O)
        if (math.hypot(rel_clean.x(), rel_clean.y()) < self.g('kf_dist')
                and abs(rel_clean.theta()) < self.g('kf_angle')):
            return
        self.add_keyframe(O, rel_clean, pts)
        self.step_ms = (time.time() - t0) * 1000

    def add_first(self, O, pts):
        g = gtsam.NonlinearFactorGraph(); v = gtsam.Values()
        g.add(gtsam.PriorFactorPose2(X(0), gtsam.Pose2(),
                                     gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-4] * 3))))
        v.insert(X(0), gtsam.Pose2())
        self.isam.update(g, v)
        self.est[0] = (0.0, 0.0, 0.0)
        self.odom_kf.append((O.x(), O.y(), O.theta()))
        self.scans.append(pts); self.trees.append(cKDTree(pts))
        self.update_tmo()

    def add_keyframe(self, O, rel_clean, pts):
        i = len(self.odom_kf)
        rel = self.noisy_rel(rel_clean)
        meas = rel; kind = 'odom'
        if self.g('edge_mode') == 'icp':
            T, rmse, frac = icp(pts, self.scans[i - 1], (rel.x(), rel.y(), rel.theta()),
                                tree=self.trees[i - 1], max_d=self.g('icp_max_d'))
            self.last_icp = (rmse, frac)
            jump = math.hypot(T[0] - rel.x(), T[1] - rel.y())
            djth = abs(wrap(T[2] - rel.theta()))
            if (rmse < self.g('icp_max_rmse') and frac > self.g('icp_min_frac')
                    and jump < self.g('icp_max_jump') and djth < self.g('icp_max_dth')):
                meas = to_p2(T); kind = 'icp'
        sig = np.array([0.03, 0.03, 0.02]) if kind == 'icp' else np.array([0.08, 0.08, 0.05])
        init = to_p2(self.est[i - 1]).compose(meas)
        g = gtsam.NonlinearFactorGraph(); v = gtsam.Values()
        g.add(gtsam.BetweenFactorPose2(X(i - 1), X(i), meas, gtsam.noiseModel.Diagonal.Sigmas(sig)))
        v.insert(X(i), init)
        self.isam.update(g, v)
        self.odom_kf.append((O.x(), O.y(), O.theta()))
        self.scans.append(pts); self.trees.append(cKDTree(pts))
        self.dist.append(self.dist[-1] + math.hypot(rel_clean.x(), rel_clean.y()))
        self.edges.append((i - 1, i, kind))
        self.refresh()
        if self.g('lc_enable') and i % self.g('lc_every') == 0:
            self.try_loop(i)
        self.update_tmo()

    def refresh(self):
        r = self.isam.calculateEstimate()
        for i in range(len(self.odom_kf)):
            p = r.atPose2(X(i))
            self.est[i] = (p.x(), p.y(), p.theta())

    # ---------- loop closure ----------
    def try_loop(self, i):
        gap, ncand = self.g('lc_gap'), self.g('lc_ncand')
        pi = np.array(self.est[i][:2])
        cands = []
        for j in range(0, i - gap):
            radius = self.g('lc_radius') + self.g('lc_radius_growth') * (self.dist[i] - self.dist[j]) * 0.1
            d = np.linalg.norm(np.array(self.est[j][:2]) - pi)
            if d < radius:
                cands.append((d, j))
        if not cands:
            self.rej['nocand'] += 1
            return
        cands.sort()
        best = None
        for _, j in cands[:ncand]:
            guess = to_p2(self.est[j]).between(to_p2(self.est[i]))
            T, rmse, frac = icp(self.scans[i], self.scans[j], (guess.x(), guess.y(), guess.theta()),
                                tree=self.trees[j], max_d=self.g('icp_max_d'))
            if best is None or rmse < best[1]:
                best = (T, rmse, frac, j, guess)
        T, rmse, frac, j, guess = best
        jump = math.hypot(T[0] - guess.x(), T[1] - guess.y())
        djth = abs(wrap(T[2] - guess.theta()))
        trans = math.hypot(T[0], T[1])
        self.last_lc = dict(i=i, j=j, rmse=round(rmse, 3), frac=round(frac, 2),
                            jump=round(jump, 3), dth=round(djth, 3), trans=round(trans, 3),
                            ncand=len(cands))
        if rmse > self.g('lc_max_rmse'):
            self.rej['rmse'] += 1; return
        if frac < self.g('lc_min_frac'):
            self.rej['frac'] += 1; return
        if jump > self.g('lc_max_jump') or djth > self.g('lc_max_dth'):
            self.rej['jump'] += 1; return
        if trans > self.g('lc_max_trans'):
            self.rej['dist'] += 1; return
        if any(k == 'lc' and abs(a - j) < 8 and abs(b - i) < 8 for a, b, k in self.edges):
            self.rej['ridond'] += 1; return
        base = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 0.03]))
        rob = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
        g = gtsam.NonlinearFactorGraph()
        g.add(gtsam.BetweenFactorPose2(X(j), X(i), to_p2(T), rob))
        self.isam.update(g, gtsam.Values())
        for _ in range(3):
            self.isam.update()
        self.edges.append((j, i, 'lc'))
        self.n_lc += 1
        self.refresh()
        self.get_logger().info(
            f'Loop closure {j}->{i} rmse={rmse:.3f} frac={frac:.2f} salto={jump:.3f} m trans={trans:.2f} m')

    # ---------- TF ----------
    def update_tmo(self):
        k = len(self.odom_kf) - 1
        self.T_mo = to_p2(self.est[k]).compose(to_p2(self.odom_kf[k]).inverse())

    def pub_tf(self):
        if not self.have_odom or not self.odom_kf:
            return
        t = TransformStamped()
        t.header.stamp = self.odom_stamp
        t.header.frame_id = self.g('map_frame')
        t.child_frame_id = self.g('odom_frame')
        t.transform.translation.x = self.T_mo.x()
        t.transform.translation.y = self.T_mo.y()
        h = self.T_mo.theta() / 2
        t.transform.rotation.z = math.sin(h); t.transform.rotation.w = math.cos(h)
        self.tfb.sendTransform(t)

    # ---------- debug ----------
    def mk_path(self, poses, frame):
        p = Path(); p.header.frame_id = frame; p.header.stamp = self.get_clock().now().to_msg()
        for q in poses:
            ps = PoseStamped(); ps.header = p.header
            ps.pose.position.x, ps.pose.position.y = q[0], q[1]
            ps.pose.orientation.z = math.sin(q[2] / 2); ps.pose.orientation.w = math.cos(q[2] / 2)
            p.poses.append(ps)
        return p

    def pub_debug(self):
        if not self.odom_kf:
            return
        mf = self.g('map_frame')
        self.pub_path.publish(self.mk_path([self.est[i] for i in range(len(self.est))], mf))
        self.pub_opath.publish(self.mk_path(self.odom_kf, self.g('odom_frame')))
        ma = MarkerArray()
        for mid, kinds, col in ((0, ('odom', 'icp'), (0.1, 0.9, 0.1)), (1, ('lc',), (1.0, 0.1, 0.1))):
            mk = Marker(); mk.header.frame_id = mf; mk.id = mid
            mk.type = Marker.LINE_LIST; mk.action = Marker.ADD
            mk.scale.x = 0.02 if mid == 0 else 0.04
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = (*col, 1.0)
            for a, b, k in self.edges:
                if k in kinds:
                    mk.points.append(Point(x=self.est[a][0], y=self.est[a][1]))
                    mk.points.append(Point(x=self.est[b][0], y=self.est[b][1]))
            ma.markers.append(mk)
        self.pub_graph.publish(ma)
        n = len(self.odom_kf)
        o = np.array(self.odom_kf)[:, :2]; e = np.array([self.est[i][:2] for i in range(n)])
        ate = float(np.sqrt(np.mean(np.sum(((e - e[0]) - (o - o[0])) ** 2, axis=1))))
        st = dict(nodi=n, archi=len(self.edges), loop_closure=self.n_lc,
                  archi_icp=sum(1 for x in self.edges if x[2] == 'icp'),
                  archi_odom=sum(1 for x in self.edges if x[2] == 'odom'),
                  rifiuti=self.rej, ultimo_icp_rmse=round(self.last_icp[0], 4),
                  ultimo_icp_frac=round(self.last_icp[1], 3),
                  ultimo_tentativo_lc=self.last_lc,
                  step_ms=round(self.step_ms, 1), percorso_m=round(self.dist[-1], 2),
                  ate_rmse_vs_odom=round(ate, 4))
        self.pub_status.publish(String(data=json.dumps(st)))

    def pub_occ(self):
        if not self.odom_kf:
            return
        res, size = self.g('map_res'), self.g('map_size')
        n = int(size / res); half = size / 2
        rmax = self.g('max_range')
        logodds = np.zeros((n, n), dtype=np.float32)
        for i, pts in enumerate(self.scans):
            x, y, th = self.est[i]
            c, s = math.cos(th), math.sin(th)
            w = pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])
            o = np.array([x, y]); v = w - o
            r = np.linalg.norm(v, axis=1); u = v / np.maximum(r, 1e-6)[:, None]
            for k in np.arange(0.0, rmax, res):
                mk = k < r - res
                f = o + u[mk] * k
                ix = ((f[:, 0] + half) / res).astype(int); iy = ((f[:, 1] + half) / res).astype(int)
                kk = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
                np.add.at(logodds, (iy[kk], ix[kk]), -0.1)
            ix = ((w[:, 0] + half) / res).astype(int); iy = ((w[:, 1] + half) / res).astype(int)
            kk = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            np.add.at(logodds, (iy[kk], ix[kk]), 0.9)
        grid = np.full((n, n), -1, dtype=np.int8)
        grid[logodds < -0.3] = 0
        grid[logodds > 0.5] = 100
        m = OccupancyGrid()
        m.header.frame_id = self.g('map_frame'); m.header.stamp = self.get_clock().now().to_msg()
        m.info.resolution = res; m.info.width = n; m.info.height = n
        m.info.origin.position.x = -half; m.info.origin.position.y = -half
        m.info.origin.orientation.w = 1.0
        m.data = grid.flatten().tolist()
        self.pub_map.publish(m)


def main():
    rclpy.init()
    node = GraphSlam()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()