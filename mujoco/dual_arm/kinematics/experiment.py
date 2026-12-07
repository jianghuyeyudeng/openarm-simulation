"""Reachability witnesses and singular configurations of the complete dual arm."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dual_load import scene, SOCKET, SEATED

SIDES = ("left", "right")
PARK = [0., -.2, 0., .15, 0., 0., 0.]
GRID = .05
TOL = .0005
LENGTH = .30
RANK_TOL = 1e-7


class Rig:
    def __init__(self):
        self.m = scene()
        self.d = mj.MjData(self.m)
        self.d.qpos[18:21] = [5, 5, 5]  # Unloaded experiment.
        self.b = [self.m.body(s + "_link_ball").id for s in SIDES]
        self.off = [SOCKET, SOCKET * [1, 1, -1]]
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros_like(self.jp)
        self.lim = self.m.jnt_range[:7].T.copy()
        assert np.allclose(self.lim.T, self.m.jnt_range[9:16])
        self.reset()

    def reset(self):
        for i in range(2):
            self.d.qpos[9*i:9*i+9] = [*PARK, SEATED, -SEATED]

    def set(self, i, q):
        self.d.qpos[9*i:9*i+7] = q

    def fk(self):
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def point(self, i):
        b = self.b[i]
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self.off[i]

    def jac(self, i):
        mj.mj_jac(self.m, self.d, self.jp, self.jr, self.point(i), self.b[i])
        sl = slice(9*i, 9*i+7)
        return np.vstack((self.jp[:, sl], LENGTH*self.jr[:, sl]))

    def clear(self):
        mj.mj_collision(self.m, self.d)
        return not np.any(self.d.contact.dist < -1e-6)

    def ik(self, i, target, start):
        q = start.copy()
        for _ in range(24):
            self.set(i, q)
            self.fk()
            err = target - self.point(i)
            if np.linalg.norm(err) <= TOL:
                return q if self.clear() else None
            j = self.jac(i)[:3]
            delta = j.T @ np.linalg.solve(j @ j.T + .00002*np.eye(3), err)
            new = np.clip(q + delta / max(1, abs(delta).max()/.22), *self.lim)
            if abs(new-q).max() < 1e-8:
                break
            q = new
        return None


def sample(r, i, samples):
    q_ok, pos, sigma = [], [], []
    r.reset()
    for q in samples:
        r.set(i, q)
        r.fk()
        if r.clear():
            j = r.jac(i)
            sigma.append([np.linalg.svd(a, compute_uv=False)[-1] for a in (j[:3], j)])
            pos.append(r.point(i))
            q_ok.append(q)
    return tuple(map(np.array, (q_ok, pos, sigma)))


def grid_search(r, i, good, pos):
    keys = np.stack(np.meshgrid(np.arange(-14, 15), np.arange(-16, 17),
                                np.arange(29), indexing="ij"), axis=-1).reshape(-1, 3)
    distances, seeds = cKDTree(pos).query(keys*GRID, k=6)
    keys_ok, q_ok = [], []
    for key, ds, inds in zip(keys, distances, seeds):
        target = key*GRID
        for dist, idx in zip(ds, inds):
            if dist > .095:
                break
            q = r.ik(i, target, good[idx])
            if q is not None:
                keys_ok.append(key)
                q_ok.append(q)
                break
    return np.array(keys_ok), np.array(q_ok)


def singularities(r, i, good, sig):
    records = []
    for k, rows in enumerate((3, 6)):
        # The unconstrained direction u is pinned to the unit sphere.
        # A nonzero left-null vector is a certificate of local task rank loss.
        def residual(x):
            r.set(i, x[:7])
            r.fk()
            u = x[7:]
            return np.r_[u @ r.jac(i)[:rows], u @ u - 1]
        found = []
        for idx in np.argsort(sig[:, k])[:50]:
            q = good[idx]
            r.set(i, q)
            r.fk()
            u = np.linalg.svd(r.jac(i)[:rows])[0][:, -1]
            res = least_squares(residual, np.r_[q, u],
                                bounds=(np.r_[r.lim[0], [-1.1]*rows],
                                        np.r_[r.lim[1], [1.1]*rows]),
                                max_nfev=120, gtol=2e-14, ftol=1e-14, xtol=2e-14)
            q = res.x[:7]
            r.set(i, q)
            mj.mj_forward(r.m, r.d)
            if not r.clear():
                continue
            j = r.jac(i)[:rows]
            sv = np.linalg.svd(j, compute_uv=False)
            p = r.point(i)
            if all(np.linalg.norm(p - rec["xyz_m"]) > .06 for rec in found):
                found.append(dict(side=SIDES[i], task=["position", "pose"][k],
                                  xyz_m=p.tolist(), q_deg=np.rad2deg(q).tolist(),
                                  sv=sv.tolist(), rank=int(sum(sv > RANK_TOL))))
            if sum(rec["rank"] < rows for rec in found) >= 5:
                break
        found.sort(key=lambda rec: rec["sv"][-1])
        records.extend(found[:8])
    return records


def verify(r, sides, keys, qs):
    r.reset()
    max_error = 0.
    for key, qset in zip(keys, qs):
        for i, q in zip(sides, qset):
            assert np.all(q >= r.lim[0]) and np.all(q <= r.lim[1])
            r.set(i, q)
        mj.mj_forward(r.m, r.d)
        assert not np.any(r.d.contact.dist < -1e-6)
        for i in sides:
            offset = [0, (1-2*i)*.10, 0] if len(sides) == 2 else np.zeros(3)
            max_error = max(max_error, np.linalg.norm(r.point(i) - key*GRID - offset))
    assert max_error <= TOL
    return max_error


def pair_search(r, data):
    right = {tuple(key): q for key, q in zip(data["right_key"], data["right_q"])}
    keys, qs = [], []
    for key, lq in zip(data["left_key"], data["left_q"]):
        rq = right.get(tuple(key - [0, 4, 0]))
        if rq is None:
            continue
        r.set(0, lq)
        r.set(1, rq)
        r.fk()
        if r.clear():
            keys.append(key - [0, 2, 0])
            qs.append([lq, rq])
    return np.array(keys), np.array(qs)


def check_jac(r, i, q):
    h = 1e-5
    columns = []
    r.reset()
    for delta in h*np.eye(7):
        poses = []
        for sign in (-1, 1):
            r.set(i, q + sign*delta)
            r.fk()
            poses.append((r.point(i), r.d.xmat[r.b[i]].reshape(3, 3).copy()))
        (pa, a), (pb, b) = poses
        columns.append(np.r_[pb-pa, LENGTH*Rotation.from_matrix(b @ a.T).as_rotvec()]/(2*h))
    r.set(i, q)
    r.fk()
    return abs(np.array(columns).T-r.jac(i)).max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--power", type=int, default=15, help="Sobol samples per arm = 2**power")
    args = parser.parse_args()
    r = Rig()
    sample_q = qmc.scale(qmc.Sobol(7, scramble=True, seed=706).random_base2(args.power), *r.lim)
    summary = dict(mujoco=mj.__version__, samples_per_side=len(sample_q), grid_m=GRID,
                   park_rad=PARK, limits_deg=np.rad2deg(r.lim.T).tolist())
    data, records = {}, []
    for i, side in enumerate(SIDES):
        good, pos, sig = sample(r, i, sample_q)
        print(side, "collision-free samples", len(good), flush=True)
        keys, qs = grid_search(r, i, good, pos)
        data[side+"_key"], data[side+"_q"] = keys, qs
        records.extend(singularities(r, i, good, sig))
        error = verify(r, [i], keys, qs[:, None, :])
        summary[side] = dict(count=len(keys), clear_samples=len(good), max_error_m=error,
                             bounds_m=(np.array([keys.min(0), keys.max(0)])*GRID).tolist(),
                             sampled_minima=sig.min(0).tolist())
        print(side, summary[side], flush=True)
    lk, rk = (set(map(tuple, data[s+"_key"])) for s in SIDES)
    summary.update(common=len(lk & rk), union=len(lk | rk))
    keys, qs = pair_search(r, data)
    data["pair_key"], data["pair_q"] = keys, qs
    summary["pair"] = dict(count=len(keys), max_error_m=verify(r, [0, 1], keys, qs),
                           bounds_m=(np.array([keys.min(0), keys.max(0)])*GRID).tolist())
    for rec in records:
        i = SIDES.index(rec["side"])
        rec["fd_max_error"] = check_jac(r, i, np.deg2rad(rec["q_deg"]))
    np.savez_compressed(HERE/"witnesses.npz", **data)
    for name, obj in [("results", summary), ("singularities", records)]:
        (HERE/(name + ".json")).write_text(json.dumps(obj, indent=2))
    print(summary["pair"], flush=True)


if __name__ == "__main__":
    main()
