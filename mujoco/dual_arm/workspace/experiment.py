"""MuJoCo position workspace and two-handed fixed-pose reachability for OpenArm."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

# Each worker solves many small Jacobian systems.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
SCENE = ROOT.parent / "carry.xml"
PARK = np.array([0., -.2, 0., .15, 0., 0., 0., .2, -.2])
MIRROR = np.array([1, -1, 1])
SEED = 20261124
TOL = .0005
PEN = 1e-6
METHODS = ("locked", "mobile", "cooperative")
LEFT, RIGHT = ("left_", "right_")


class Robot:
    def __init__(self, mode):
        tree = ET.parse(SCENE)
        tree.find("compiler").set("meshdir", str((SCENE.parent / "../../meshes").resolve()))
        world = tree.find("worldbody")
        for geom in list(world.findall("geom")):
            if geom.get("name", "").startswith(("bench", "leg_")):
                world.remove(geom)
        load = world.find("body[@name='load']")
        if mode != "pair":
            for geom in load.findall("geom"):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
        if mode == "isolated":
            for body in world.iter("body"):
                if body.get("name","").startswith(RIGHT):
                    for geom in body.findall("geom"):
                        geom.set("contype", "0")
                        geom.set("conaffinity", "0")
        self.m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
        self.d = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m, self.d, self.m.key("pick").id)
        mj.mj_forward(self.m, self.d)
        self.first = 9 if mode == "right_parked" else 0
        self.tcp = self.d.site("right_tcp" if self.first else "left_tcp")
        self.tcp_id = self.tcp.id
        self.wrist = self.d.body("left_link_ball")
        self.goal_rot = self.tcp.xmat.copy().reshape(3,3)
        self.offset = self.tcp.xpos.copy() - self.d.body("load").xpos
        self.width = self.tcp.xpos[1] - self.d.site("right_tcp").xpos[1]
        self.home = self.d.qpos[:7].copy()
        self.d.qpos[:9] = self.d.qpos[9:18] = PARK
        self.limits = self.m.jnt_range[:7].copy()
        self.jp = np.zeros((3,self.m.nv))
        self.jr = np.zeros_like(self.jp)
        self.allowed = set()
        for side in ("left", "right"):
            for i in range(self.m.ngeom):
                if self.m.geom(i).name.startswith((side+"_link_fingerdrive_contact_",side+"_link_fingerfollow_contact_")):
                    self.allowed.add(frozenset((i,self.m.geom(side+"_handle").id)))

    def pose(self):
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def clear(self, pair=False):
        mj.mj_collision(self.m,self.d)
        for c in self.d.contact:
            if c.dist < -PEN:
                if pair and frozenset(c.geom) in self.allowed and c.dist >= -.001:
                    continue
                return False
        return True

    def solve(self, goal, guess, mode):
        fixed = mode == "cooperative"
        n = 4 if mode == "locked" else 7
        q = self.d.qpos[self.first:self.first+n]
        self.d.qpos[self.first:self.first+7] = guess
        for _ in range(22):
            self.pose()
            delta = goal - self.tcp.xpos
            if fixed:
                rv = Rotation.from_matrix(self.goal_rot @ self.tcp.xmat.reshape(3,3).T).as_rotvec()
            if np.linalg.norm(delta) <= TOL and (not fixed or np.linalg.norm(rv) <= np.deg2rad(.15)):
                return self.d.qpos[self.first:self.first+7].copy() if self.clear() else None
            mj.mj_jacSite(self.m,self.d,self.jp,self.jr,self.tcp_id)
            jac = self.jp[:,self.first:self.first+n]
            if fixed:
                jac = np.vstack((jac,.15*self.jr[:,:n]))
                delta = np.r_[delta,.15*rv]
            change = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5*np.eye(len(delta)), delta)
            scale = min(1., .20 / max(1e-12,np.max(abs(change))))
            prev = q.copy()
            q[:] = np.clip(q + scale*change, self.limits[:n,0],self.limits[:n,1])
            if np.max(abs(prev-q)) < 1e-7:
                break
        return None


def sample_batch(args):
    batch, power, cache = args
    env = Robot("parked")
    solo = Robot("isolated")
    u = qmc.Sobol(7, scramble=True, seed=SEED+batch).random_base2(power)
    q = qmc.scale(u,*env.limits.T)
    neutral = np.zeros_like(q)
    neutral[:,:4] = q[:,:4]
    for name,values in (("locked",neutral),("mobile",q)):
        points = np.empty((len(q),3)); ok = np.zeros(len(q),bool)
        for i, angles in enumerate(values):
            env.d.qpos[:7] = angles
            env.pose()
            points[i] = env.tcp.xpos
            ok[i] = env.clear()
        np.savez(Path(cache)/f"{name}_{batch}.npz", xyz=points[ok], q=values[ok])
    # For the exact fixed world orientation invert the terminal intrinsic XYZ rotation.
    matrices = np.empty((len(q),3,3))
    for i,angles in enumerate(neutral):
        solo.d.qpos[:7] = angles
        mj.mj_kinematics(solo.m,solo.d)
        matrices[i] = solo.wrist.xmat.reshape(3,3)
    wrists = Rotation.from_matrix(matrices.transpose(0,2,1) @ solo.goal_rot).as_euler("XYZ")
    good = np.all((wrists >= solo.limits[4:,0]) & (wrists <= solo.limits[4:,1]),axis=1)
    cfg = np.column_stack((q[good,:4],wrists[good]))
    pts, valid = [], []
    for angles in cfg:
        solo.d.qpos[:7] = angles
        solo.pose()
        if solo.clear():
            pts.append(solo.tcp.xpos.copy())
            valid.append(angles)
    np.savez(Path(cache)/f"cooperative_{batch}.npz",xyz=pts,q=valid)


def init_worker(cache):
    global DATA, SINGLE, RIGHT_PARKED, SOLO, PAIR
    DATA = {}
    for mode in METHODS:
        parts = [np.load(p) for p in sorted(Path(cache).glob(f"{mode}_*.npz"))]
        points = np.concatenate([part["xyz"] for part in parts])
        qs = np.concatenate([part["q"] for part in parts])
        DATA[mode] = (cKDTree(points), qs)
        for part in parts:
            part.close()
    SINGLE, RIGHT_PARKED, SOLO, PAIR = [Robot(mode) for mode in ("parked","right_parked","isolated","pair")]


def candidates(env, point, mode, k, radius):
    tree, seeds = DATA[mode]
    ds, rows = tree.query(point,k=k)
    for d,i in zip(ds,rows):
        if d > radius:
            break
        q = env.solve(point*MIRROR if env.first else point,seeds[i],mode)
        if q is not None:
            yield q


def solve_chunk(args):
    indices, h, k = args
    results = [[],[],[],[],[]]
    radius = .060  # spatial prefilter on the seed bank, independent of grid resolution
    points = indices*h
    for mode_idx,mode in enumerate(METHODS):
        bounds = DATA[mode][0]
        if mode == "cooperative":
            targets = points+SOLO.offset
            targets_r = points*MIRROR+SOLO.offset
            near = (bounds.query(targets)[0]<radius) & (bounds.query(targets_r)[0]<radius)
        else:
            near = bounds.query(points)[0]<radius
        if mode == "mobile":
            # A verified solution with a neutral wrist also satisfies the mobile-wrist experiment.
            inherited = {tuple(row[0]):row[1] for row in results[0]}
        for idx in np.flatnonzero(near if mode!="mobile" else np.ones(len(indices),bool)):
            cell = indices[idx]
            if mode=="mobile" and tuple(cell) in inherited:
                results[1].append((cell,inherited[tuple(cell)]))
                continue
            if not near[idx]:
                continue
            if mode!="cooperative":
                q = next(candidates(SINGLE,points[idx],mode,k,radius),None)
                if q is not None:
                    results[mode_idx].append((cell,q))
                continue
            # Try different elbow solutions if the first joint pair collides.
            left = candidates(SOLO,targets[idx],mode,k,radius)
            right = candidates(SOLO,targets_r[idx],mode,k,radius)
            # Do not interleave generators sharing a mutable data buffer across solve() iterations.
            qrs = []
            found = False
            for ql in left:
                if not qrs:
                    qr = next(right,None)
                    if qr is None:
                        break
                    qrs.append(qr)
                for qr in qrs:
                    if pair_ok(ql,qr,points[idx]):
                        found = True
                        break
                if not found:
                    for qr in right:
                        qrs.append(qr)
                        if pair_ok(ql,qr,points[idx]):
                            found = True
                            break
                if found:
                    results[2].append((cell,np.r_[ql,qr]))
                    break
    # The fixed stand is represented by a large hull plus a separate right plate.
    # Verify the actual right-arm collision geometry; seek another IK branch when needed.
    for mi,mode in enumerate(("locked","mobile")):
        known = {tuple(c):q for c,q in results[mi]}
        inherited = {} if mi==0 else {tuple(c*MIRROR):q for c,q in results[3]}
        near = DATA[mode][0].query(points)[0] < radius
        for i,cell in enumerate(indices):
            qi = inherited.get(tuple(cell))
            if qi is None:
                qi = known.get(tuple(cell))
                if qi is not None:
                    RIGHT_PARKED.d.qpos[9:16] = qi
                    RIGHT_PARKED.pose()
                    if not RIGHT_PARKED.clear() or np.linalg.norm(RIGHT_PARKED.tcp.xpos-points[i]*MIRROR)>TOL:
                        qi = None
                if qi is None and near[i]:
                    qi = next(candidates(RIGHT_PARKED,points[i],mode,k,radius),None)
            if qi is not None:
                results[3+mi].append((cell*MIRROR,qi))
    return results


def pair_ok(ql,qr,center):
    d = PAIR.d
    d.qpos[:7],d.qpos[9:16] = ql,qr
    # Fixed nominal grip. Contact force / weight support is evaluated in the separate carry replay.
    d.qpos[7:9] = d.qpos[16:18] = [.18,-.18]
    d.qpos[18:21] = center
    d.qpos[21:] = [1,0,0,0]
    PAIR.pose()
    return PAIR.clear(pair=True)


def compute_grid(pool,h,k):
    # Box covers both complete kinematic chains, from the floor past the upper reach.
    ranges = [np.arange(np.ceil(lo/h),np.floor(hi/h)+1,dtype=int)
              for lo,hi in [(-.70,.74),(-.85,.85),(0,1.40)]]
    cells = np.array(np.meshgrid(*ranges,indexing="ij")).reshape(3,-1).T
    chunks = [(a,h,k) for a in np.array_split(cells,max(1,len(cells)//200))]
    out = [[],[],[],[],[]]
    for returned in pool.map(solve_chunk,chunks):
        for target,rows in zip(out,returned):
            target.extend(rows)
    return out


def save_grid(out,h,folder):
    arrays = {"pitch_m":h}
    summary = {}
    for mode,rows in zip((*METHODS,"right_locked","right_mobile"),out):
        cells = np.array([r[0] for r in rows],dtype=np.int16).reshape(-1,3)
        cfg = np.array([r[1] for r in rows]).reshape(-1,14 if mode=="cooperative" else 7)
        arrays[mode+"_indices"] = cells
        arrays[mode+"_q"] = cfg
        points = cells*h
        stats = {"centers":len(cells),"volume_l":round(len(cells)*h**3*1000,3),
                 "xyz_min_m":points.min(0).round(4).tolist(),"xyz_max_m":points.max(0).round(4).tolist()}
        summary[mode] = stats
    for mode in ("locked","mobile"):
        left = set(map(tuple,arrays[mode+"_indices"]))
        right = set(map(tuple,arrays["right_"+mode+"_indices"]))
        summary[mode].update(overlap_centers=len(left&right),overlap_l=round(len(left&right)*h**3*1000,3),
                             union_l=round(len(left|right)*h**3*1000,3))
    np.savez_compressed(folder/f"witnesses_{round(h*1000)}mm.npz",**arrays)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--power",type=int,default=17,help="Sobol points per scramble are 2**power")
    p.add_argument("--neighbors",type=int,default=6)
    p.add_argument("--pitches",type=float,nargs="+",default=[.04,.03,.025])
    p.add_argument("--output",type=Path,default=ROOT)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    env=Robot("parked")
    report={"source_sha256":hashlib.sha256(SCENE.read_bytes()).hexdigest(),"mujoco":mj.__version__,
            "scrambles":4,"points_per_scramble":2**args.power,"seed":SEED,"neighbors":args.neighbors,
            "park_q_rad":PARK.tolist(),"grip_width_m":env.width,"handle_offset_m":env.offset.tolist(),
            "tolerance_m":TOL,"grids":{}}
    with tempfile.TemporaryDirectory() as cache:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(sample_batch,[(i,args.power,cache) for i in range(4)]))
        report["seed_counts"]={m:sum(len(np.load(f)["q"]) for f in Path(cache).glob(m+"_*.npz")) for m in METHODS}
        print("Seed banks",report["seed_counts"],flush=True)
        with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(cache,)) as pool:
            for h in args.pitches:
                report["grids"][str(round(h*1000))]=save_grid(compute_grid(pool,h,args.neighbors),h,args.output)
                (args.output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
                print(f"Grid {h} m",report["grids"][str(round(h*1000))],flush=True)


if __name__=="__main__":
    main()
