"""Replay every archived 25 mm witness with MuJoCo's full position pipeline."""
import json
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from experiment import ROOT, Robot, PARK, MIRROR, PEN, TOL


def main():
    data=np.load(ROOT/"witnesses_25mm.npz")
    checks={}
    for mode in ("locked","right_locked","mobile","right_mobile","cooperative"):
        pair=mode=="cooperative"
        right=mode.startswith("right_")
        env=Robot("pair" if pair else ("right_parked" if right else "parked"))
        d,m=env.d,env.m
        sides=("left","right") if pair else (("right",) if right else ("left",))
        ids=[d.site(side+"_tcp").id for side in sides]
        mj.mj_resetDataKeyframe(m,d,m.key("pick").id)
        mj.mj_forward(m,d)
        rots=[Rotation.from_matrix(d.site_xmat[i].reshape(3,3)) for i in ids]
        d.qpos[:9]=d.qpos[9:18]=PARK
        max_error=max_angle=max_reach=0.
        invalid=0
        for idx,q in zip(data[mode+"_indices"],data[mode+"_q"]):
            xyz=idx*data["pitch_m"]
            if pair:
                d.qpos[:7],d.qpos[9:16]=q.reshape(2,7)
                d.qpos[7:9]=d.qpos[16:18]=[.18,-.18]
                d.qpos[18:21]=xyz;d.qpos[21:]=[1,0,0,0]
                goals=[xyz+env.offset,xyz+env.offset*MIRROR]
            else:
                start=9 if right else 0
                d.qpos[start:start+7]=q
                goals=[xyz]
            mj.mj_fwdPosition(m,d)
            bad=bool(np.any(d.qpos[:18] < m.jnt_range[:18,0]-1e-12) or np.any(d.qpos[:18] > m.jnt_range[:18,1]+1e-12))
            for i,ref,goal in zip(ids,rots,goals):
                e=np.linalg.norm(d.site_xpos[i]-goal)
                max_error=max(max_error,e);bad |= e>TOL+1e-10
                if pair:
                    angle=np.rad2deg((Rotation.from_matrix(d.site_xmat[i].reshape(3,3)).inv()*ref).magnitude())
                    max_angle=max(max_angle,angle);bad |= angle>.1500001
                else:
                    max_reach=max(max_reach,np.linalg.norm(d.site_xpos[i]-d.xanchor[start]))
            for c in d.contact:
                if c.dist < -PEN and not (pair and frozenset(c.geom) in env.allowed and c.dist>=-.001):
                    bad=True
            invalid+=int(bad)
        checks[mode]=dict(verified=len(data[mode+"_q"])-invalid,invalid=invalid,max_position_error_mm=round(1000*max_error,6))
        if pair:checks[mode]["max_orientation_error_deg"]=round(max_angle,6)
        else:checks[mode]["largest_witness_shoulder_radius_m"]=round(max_reach,5)
    (ROOT/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)
    if any(c["invalid"] for c in checks.values()):raise SystemExit(1)


if __name__=="__main__":
    main()
