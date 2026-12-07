"""Interactive replay of verified static configurations; keys 1–6 and N/P."""
import argparse
import json
import queue
import time
import mujoco.viewer
from experiment import HERE, SIDES, GRID, Rig, mj, np

MODES = ("left", "right", "pair", "position", "pose", "loop")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="loop")
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    rig = Rig()
    data = np.load(HERE/"witnesses.npz")
    with np.load(HERE/"trajectory.npz") as archive:
        path = dict(archive)
    records = json.loads((HERE/"singularities.json").read_text())
    mode, idx = args.mode, args.index
    keys = queue.SimpleQueue()
    rig.fk()
    mj.mj_forward(rig.m, rig.d)
    eye = np.eye(3).ravel()
    with mujoco.viewer.launch_passive(rig.m, rig.d, key_callback=keys.put) as viewer:
        viewer.cam.lookat[:] = [0, 0, .66]
        viewer.cam.distance = 2.3
        viewer.cam.azimuth = 145
        viewer.cam.elevation = -17
        changed = True
        running = True
        print("1 左臂  2 右臂  3 双手  4 位置奇异  5 位姿奇异  6 双手轨迹  T 播放/暂停轨迹  N 下一个  P 上一个", flush=True)
        while viewer.is_running():
            while not keys.empty():
                key = keys.get()
                if 49 <= key <= 54:
                    mode, idx = MODES[key-49], 0
                    running = True
                elif key == 84:
                    running = not running
                elif key in (78, 80):
                    running = False
                    idx += 1 if key == 78 else -1
                else:
                    continue
                changed = True
            if changed:
                with viewer.lock():
                    rig.reset()
                    if mode == "loop":
                        idx = int(np.clip(idx, 0, len(path["q"])-1))
                        active = (0, 1)
                        for i in active:
                            rig.set(i, path["q"][idx,i])
                        points = path["center"][::4]
                        label = "双手中点 " + str(np.round(path["center"][idx], 4))
                    elif mode in MODES[:3]:
                        qset = data[mode+"_q"]
                        idx %= len(qset)
                        active = (0, 1) if mode == "pair" else (SIDES.index(mode),)
                        for i, q in zip(active, qset[idx].reshape(-1, 7)):
                            rig.set(i, q)
                        coords = data[mode+"_key"]*GRID
                        points = coords[::max(1, int(np.ceil(len(coords)/900)))]
                        label = "目标 / 双手模式为中点 " + str(coords[idx])
                    else:
                        group = [v for v in records if v["task"] == mode and
                                 v["rank"] < (3 if mode == "position" else 6)]
                        idx %= len(group)
                        item = group[idx]
                        active = (SIDES.index(item["side"]),)
                        rig.set(active[0], np.deg2rad(item["q_deg"]))
                        points = np.array([v["xyz_m"] for v in group])
                        label = f'{item["side"]}  rank={item["rank"]}  TCP={np.round(item["xyz_m"],4)}'
                    mj.mj_forward(rig.m, rig.d)
                    sc = viewer.user_scn
                    sc.ngeom = 0
                    for xyz, size, color in [
                        *((p, .005, [.16, .65, .88, .45]) for p in points),
                        *((rig.point(i), .014, [1, .27, .08, 1]) for i in active)
                    ]:
                        if sc.ngeom >= sc.maxgeom:
                            break
                        mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                        [size]*3, xyz, eye, color)
                        sc.ngeom += 1
                    if mode != "loop" or not running or idx % 60 == 0:
                        print(mode, idx, label, flush=True)
                changed = False
            viewer.sync()
            time.sleep(.03)
            if mode == "loop" and running and idx < len(path["q"])-1:
                idx += 1
                changed = True


if __name__ == "__main__":
    main()
