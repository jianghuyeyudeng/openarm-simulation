"""Independent local pick / hold / return trials using workspace witnesses and the 200 g workpiece."""
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from experiment import ROOT, SCENE, MIRROR, Robot
sys.path.insert(0,str(SCENE.parent))
from carry import ContactMonitor, KP, KD

# Reference locations in the study volume. Choose the nearest certified grid point for each.
LOCATIONS = [(0.4,0,.4),(.325,.05,.45),(.325,-.05,.45),(.425,0,.65),(.3,0,.75),
             (.325,.05,.4),(.325,-.05,.4)]
LIFT = .035


def table_model(center):
    tree = ET.parse(SCENE)
    tree.find("compiler").set("meshdir",str((SCENE.parent/"../../meshes").resolve()))
    w = tree.find("worldbody")
    load = w.find("body[@name='load']")
    shift = center - np.fromstring(load.get("pos"),sep=" ")
    for geom in w.findall("geom"):
        name=geom.get("name","")
        if name != "bench" and not name.startswith("leg_"):
            continue
        pos=np.fromstring(geom.get("pos"),sep=" ")+shift
        if name.startswith("leg_"):
            size=np.fromstring(geom.get("size"),sep=" ")
            size[2]+=shift[2]/2
            pos[2]=size[2]
            geom.set("size"," ".join(map(str,size)))
        geom.set("pos"," ".join(map(str,pos)))
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))


def trial(center, seed, alternatives=None):
    result={"center_m":center.round(4).tolist(),"passed":False}
    env = Robot("isolated")
    tracks=[]
    if alternatives is not None:
        # Reserve joint headroom for gravity and contact deflection during tracking.
        env.limits += np.array([.025,-.025])
    for side_idx, c in enumerate((center,center*MIRROR)):
        seeds = [seed[side_idx]] if alternatives is None else [seed[side_idx], env.home, *alternatives[:,side_idx]]
        best, best_score = None, -np.inf
        for initial in seeds:
            q=np.clip(initial, *env.limits.T)
            branch=[]
            for dz in np.linspace(0,LIFT,11):
                q=env.solve(c+env.offset+[0,0,dz],q,"cooperative")
                if q is None:
                    break
                branch.append(q)
            if len(branch)!=11:
                continue
            branch=np.array(branch)
            margin=np.minimum(branch-env.limits[:,0],env.limits[:,1]-branch)
            score=np.min(margin) - .25*np.max(abs(np.diff(branch,axis=0)))
            if score>best_score:
                best,best_score=branch,score
        if best is None:
            return dict(result,stage="local_lift_IK",arm=side_idx)
        tracks.append(best)
    track=np.stack(tracks,axis=1)
    m=table_model(center); d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key("pick").id)
    q=d.qpos[:18].reshape(2,9);dq=d.qvel[:18].reshape(2,9)
    ctrl=d.ctrl.reshape(2,8); bias=d.qfrc_bias[:18].reshape(2,9)
    q[:,:7]=track[0];d.qpos[18:21]=center
    mj.mj_forward(m,d)
    monitor=ContactMonitor(m);dt=m.opt.timestep
    held=0.;min_height=np.inf;shares=np.zeros(2)
    no_collision=limits_ok=flight_contact=on_table=True
    took_off=landed=False;opening=.35
    limits=m.jnt_range[:18].reshape(2,9,2)
    for phase,seconds,open_goal in [("close",1.5,0),("lift",2.,0),("hold",1.,0),("lower",2.,0),
                                     ("release",1.,.35),("retreat",2.,.35)]:
        start=opening
        for k in range(1,round(seconds/dt)+1):
            u=k*dt/seconds
            blend=u**3*(10-15*u+6*u*u)
            t={"lift":blend,"retreat":blend,"hold":1.,"lower":1-blend}.get(phase,0.)
            n=np.clip(t*(len(track)-1),0,len(track)-1)
            i=int(n)
            reference=track[i]+(n-i)*(track[min(i+1,len(track)-1)]-track[i])
            ctrl[:,:7]=bias[:,:7]+KP*(reference-q[:,:7])-KD*dq[:,:7]
            opening=start+blend*(open_goal-start);ctrl[:,7]=opening
            mj.mj_step(m,d)
            touch,fz,bench,other,cross=monitor.read(m,d)
            no_collision &= not (other or cross)
            # Test geometry beyond the load: shelf, floor, support, or robot contact.
            for c in d.contact:
                a,b=c.geom
                if (a in monitor.robot or b in monitor.robot) and m.geom_bodyid[a]!=monitor.load and m.geom_bodyid[b]!=monitor.load and c.dist < -1e-6:
                    no_collision=False
            limits_ok &= bool(np.all(q>=limits[:,:,0]) and np.all(q<=limits[:,:,1]))
            h=d.body("load").xpos[2]-center[2]
            if phase=="lift" and h>.002 and not bench:took_off=True
            if phase=="lower" and bench:landed=True
            if took_off and not landed:flight_contact &= bool(touch.all() and not bench)
            if phase=="hold":
                min_height=min(min_height,h);shares+=fz*dt
                if h>.020 and touch.all() and not bench:held+=dt
            if phase=="retreat" and u>.5:on_table &= bool(bench and not touch.any())
    mj.mj_forward(m,d)
    final_err=np.linalg.norm(d.body("load").xpos-center)
    shares/=m.body_mass[monitor.load]*abs(m.opt.gravity[2])
    ok=(held>.999 and took_off and landed and flight_contact and no_collision and limits_ok and on_table
        and final_err<.005 and abs(shares.sum()-1)<.05 and min(shares)>.20
        and np.linalg.norm(d.joint("load_free").qvel[:3])<.002 and not np.any(d.warning.number))
    return dict(result,passed=bool(ok),stage="completed",hold_s=round(held,3),
                min_hold_lift_mm=round(min_height*1000,2),four_fingers_in_flight=bool(flight_contact and took_off and landed),
                hold_load_shares_pct=(100*shares).round(1).tolist(),limits_ok=bool(limits_ok),
                clear_of_unintended_contacts=bool(no_collision),released_on_table=bool(on_table),
                final_error_mm=round(final_err*1000,2))


if __name__=="__main__":
    w=np.load(ROOT/"witnesses_25mm.npz")
    xyz=w["cooperative_indices"]*w["pitch_m"]
    configs=w["cooperative_q"].reshape(-1,2,7)
    results=[]
    for target in LOCATIONS:
        index=np.argmin(np.linalg.norm(xyz-target,axis=1))
        distances=np.linalg.norm(xyz-xyz[index],axis=1)
        near=np.argsort(distances)[:160:5]
        r=trial(xyz[index],configs[index],configs[near])
        r["single_seed"]=trial(xyz[index],configs[index])
        results.append(r);print(r,flush=True)
    (ROOT/"load_trials.json").write_text(json.dumps(results,indent=2)+"\n")
