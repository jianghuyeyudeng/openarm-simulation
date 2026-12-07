"""Continue a paired IK solution along a spatial loop and replay both arms."""
from scipy.linalg import block_diag
from experiment import HERE, Rig, SIDES, mj, np, json, GRID, TOL, RANK_TOL

def main():
    r = Rig()
    w = np.load(HERE/"witnesses.npz")
    theta = np.linspace(0, 2*np.pi, 361)
    center = np.column_stack((.35+.05*np.cos(theta), .065*np.sin(theta),
                              .65+.045*np.sin(2*theta)))
    index = np.argmin(np.linalg.norm(w["pair_key"]*GRID-center[0], axis=1))
    q = w["pair_q"][index].copy()
    offsets = np.array([[0, .1, 0], [0, -.1, 0]])
    history = []
    errors = []
    for i in (0,1):
        r.set(i,q[i])
    for c in center:
        for i in (0,1):
            sol = r.ik(i, c+offsets[i], q[i])
            if sol is None:
                raise RuntimeError(f"Could not continue {SIDES[i]} at {c}")
            q[i] = sol
        mj.mj_forward(r.m, r.d)
        assert r.clear()
        errors.append([np.linalg.norm(r.point(i)-c-offsets[i]) for i in (0,1)])
        history.append(q.copy())
    history = np.array(history)
    assert np.max(errors) <= TOL
    checks = 0
    for a,b in zip(history, history[1:]):
        for t in (.25,.5,.75):
            for i in (0,1):
                r.set(i,(1-t)*a[i]+t*b[i])
            mj.mj_forward(r.m,r.d)
            assert r.clear()
            checks += 1
    np.savez_compressed(HERE/"trajectory.npz", center=center, q=history)
    detail = dict(frames=len(history), between_frame_collision_checks=checks,
                  max_tcp_error_mm=(1000*np.max(errors,axis=0)).tolist(),
                  max_step_deg=float(np.rad2deg(np.max(abs(np.diff(history,axis=0))))),
                  joint_drift_end_deg=float(np.rad2deg(abs(history[-1]-history[0]).max())))
    recs = json.loads((HERE/"singularities.json").read_text())
    detail["paired_singular"] = []
    for rec in recs:
        if rec["side"] != "left" or rec["rank"] == (3 if rec["task"]=="position" else 6):
            continue
        for i in (0,1):
            r.set(i,np.deg2rad(rec["q_deg"]))
        mj.mj_forward(r.m,r.d)
        if not r.clear():
            continue
        rows = 3 if rec["task"] == "position" else 6
        j = block_diag(*(r.jac(i)[:rows] for i in (0,1)))
        detail["paired_singular"].append(dict(task=rec["task"], rank=int(np.linalg.matrix_rank(j,tol=RANK_TOL)),
             xyz_m=[r.point(i).tolist() for i in (0,1)],q_each_deg=rec["q_deg"]))
    (HERE/"trajectory_results.json").write_text(json.dumps(detail,indent=2))
    print({k:v for k,v in detail.items() if k!="paired_singular"}, len(detail["paired_singular"]))

if __name__=="__main__":
    main()
