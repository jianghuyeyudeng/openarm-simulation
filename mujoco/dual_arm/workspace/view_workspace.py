"""Inspect a grid witness on the real MuJoCo model; drag to orbit, scroll to zoom."""
import argparse
import time
import numpy as np
import mujoco as mj
from experiment import ROOT, Robot, PARK


def cloud(scene, xyz, point, pitch):
    rng = np.random.default_rng(42)
    count = min(len(xyz), 1500, scene.maxgeom-scene.ngeom-1)
    for pos in xyz[rng.choice(len(xyz),count,replace=False)]:
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3,pitch*.115),pos,
                        np.eye(3).ravel(), np.array([.10,.64,.57,.65],np.float32))
        scene.ngeom+=1
    mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.010),point,
                    np.eye(3).ravel(),np.array([.95,.31,.08,1],np.float32))
    scene.ngeom+=1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["cooperative","left","right","overlap"],default="cooperative")
    p.add_argument("--point",nargs=3,type=float,default=[.4,0,.4],metavar=("X","Y","Z"))
    p.add_argument("--locked",action="store_true",help="inspect the zero-wrist baseline for single-arm point coverage")
    p.add_argument("--snapshot",help="write a PNG without opening a viewer")
    args=p.parse_args()
    pair=args.mode=="cooperative";right=args.mode=="right"
    if pair and args.locked:p.error("The fixed-grasp experiment uses the mobile wrist.")
    w=np.load(ROOT/"witnesses_25mm.npz")
    mode="locked" if args.locked else "mobile"
    key="cooperative" if pair else ("right_" if right else "")+mode
    indices=w[key+"_indices"]; q=w[key+"_q"]
    if args.mode=="overlap":
        other=set(map(tuple,w["right_"+mode+"_indices"]))
        mask=np.array([tuple(i) in other for i in indices]);indices=indices[mask];q=q[mask]
    xyz=indices*w["pitch_m"];row=np.argmin(np.linalg.norm(xyz-args.point,axis=1));point=xyz[row]
    env=Robot("pair" if pair else "parked")
    m,d=env.m,env.d
    if pair:
        d.qpos[:7],d.qpos[9:16]=q[row].reshape(2,7)
        d.qpos[7:9]=d.qpos[16:18]=[.18,-.18]
        d.qpos[18:21]=point;d.qpos[21:]=[1,0,0,0]
    else:
        d.qpos[:9]=d.qpos[9:18]=PARK
        first=9 if right else 0
        d.qpos[first:first+7]=q[row]
        m.geom_rgba[m.geom_bodyid==m.body("load").id,3]=0
    mj.mj_forward(m,d)
    def camera(c):
        c.type=mj.mjtCamera.mjCAMERA_FREE
        c.lookat[:]=[.13,0,.53];c.distance=1.75 if pair else 2.25
        c.azimuth=145;c.elevation=-19
    print("Displayed grid center (m):",point,"  distance from request (m):",np.linalg.norm(point-args.point),flush=True)
    if args.snapshot:
        from PIL import Image
        m.vis.global_.offwidth=1000;m.vis.global_.offheight=680
        cam=mj.MjvCamera();camera(cam)
        with mj.Renderer(m,height=680,width=1000) as renderer:
            renderer.update_scene(d,camera=cam)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            cloud(renderer.scene,xyz,point,w["pitch_m"])
            Image.fromarray(renderer.render()).save(args.snapshot)
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as v:
            with v.lock():
                camera(v.cam);cloud(v.user_scn,xyz,point,w["pitch_m"])
            while v.is_running():
                v.sync();time.sleep(.05)


if __name__=="__main__":
    main()
