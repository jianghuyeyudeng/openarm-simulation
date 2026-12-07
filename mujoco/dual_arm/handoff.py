"""Left-to-right, contact-only handoff using the mirrored OpenArm model."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from carry import ContactMonitor, Settings, drive, load_model, ready

# Left path, right path, and final jaw targets in radians (zero closes).
OPEN = 0.35
PHASES = (
    ("左手接近", 1.2, "approach", "park", OPEN, OPEN),
    ("左手夹紧", 0.8, "pick", "park", 0, OPEN),
    ("左手抬起", 1.6, "lift", "park", 0, OPEN),
    ("左手独持", 0.8, "high", "park", 0, OPEN),
    ("右手接近", 1.2, "high", "receive", 0, OPEN),
    ("右手夹紧", 0.8, "high", "high", 0, 0),
    ("左手松开", 0.8, "high", "high", OPEN, 0),
    ("左手撤离", 1.2, "back", "high", OPEN, 0),
    ("左手避让", 1.0, "clear", "high", OPEN, 0),
    ("右手独持", 0.8, "aside", "high", OPEN, 0),
    ("右手搬运", 1.8, "aside", "transfer", OPEN, 0),
    ("右手放下", 3.2, "aside", "lower", OPEN, 0),
    ("右手松开", 0.8, "aside", "placed", OPEN, OPEN),
    ("右手撤离", 1.2, "aside", "retreat", OPEN, OPEN),
)


def paths_for(model):
    """Cartesian waypoints shared by the two mirror-image kinematic chains."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    work = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, work, model.key("pick").id)
    mj.mj_forward(model, work)
    tcp = work.site("left_tcp")
    start_pos = tcp.xpos.copy()
    start_rot = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
    seed = work.qpos[:7].copy()
    bounds = (model.jnt_range[:7, 0] + 0.002, model.jnt_range[:7, 1] - 0.002)

    def segment(a, b):
        nonlocal seed
        path = []
        for offset in np.linspace(a, b, 13):

            def residual(q):
                work.qpos[:7] = q
                mj.mj_kinematics(model, work)
                rot = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
                return np.r_[
                    tcp.xpos - start_pos - offset,
                    0.18 * (rot.inv() * start_rot).as_rotvec(),
                    0.0001 * (q - seed),
                ]

            sol = least_squares(residual, seed, bounds=bounds, gtol=1e-12)
            if np.linalg.norm(sol.fun[:6]) > 0.001:
                raise ValueError(f"目标不可达 {offset}，残差 {sol.fun[:6]}")
            seed = sol.x
            path.append(seed)
        return np.array(path)

    zero = np.zeros(3)
    up = np.array([0, 0, 0.060])
    travel = work.site("destination").xpos - work.site("pickup").xpos
    lift = segment(zero, up)
    # Retract along the fingers' approach axis, away from the handle.
    back = segment(up, up - start_rot.as_matrix()[:, 2] * 0.055)
    seed = lift[-1]
    across = segment(up, up + travel)
    lower = segment(up + travel, travel)
    aside = back[-1].copy()
    aside[1] -= 0.55
    return dict(
        aside=aside[None],
        clear=np.array([back[-1], aside]),
        pick=lift[:1],
        approach=lift[::-1],
        lift=lift,
        high=lift[-1:],
        back=back,
        park=back[-1:],
        receive=back[::-1],
        transfer=across,
        lower=lower,
        placed=lower[-1:],
        retreat=lower[::-1],
    )


def start(mass, paths=None, pads=False, offset_mm=0.0):
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("质量必须为正数，单位为 g")
    scene = Path(__file__).with_name("handoff.xml")
    if not np.isfinite(offset_mm):
        raise ValueError("初始偏移量必须为有限数值")
    model = None
    if pads:
        spec = mj.MjSpec.from_file(str(scene))
        for geom in spec.geoms:
            if geom.name.endswith("_contact_pad"):
                geom.contype = 4
                geom.conaffinity = 7
                geom.rgba[3] = 1.0
        model = spec.compile()
    model = load_model(Settings(mass_g=mass), scene, model=model)
    if paths is None:
        paths = paths_for(model)
    data = ready(model, paths)
    data.qpos[9:16] = paths["park"][0]
    data.joint("load_free").qpos[0] += offset_mm / 1000
    mj.mj_forward(model, data)
    return model, data, paths


def interp(path, t):
    u = t * (len(path) - 1)
    i = int(u)
    return path[i] + (u - i) * (path[min(i + 1, len(path) - 1)] - path[i])


def replay(model, data, paths):
    monitor = ContactMonitor(model)
    load = data.body("load")
    initial = load.xpos.copy()
    nominal = model.key("pick").qpos[18:21]
    offset_mm = (initial[0] - nominal[0]) * 1000
    goal = nominal + data.site("destination").xpos - data.site("pickup").xpos
    dt = model.opt.timestep
    jaws = np.array([OPEN, OPEN])
    peak = np.zeros((2, 3))
    speed = np.zeros((2, 3))
    reasons = {}
    min_hold_height = {}
    flight_steps = bilateral_steps = 0
    grip_peak = np.zeros(2)
    limits = model.jnt_range[:18].reshape(2, 9, 2)
    wrist_caps = model.actuator_forcerange.reshape(2, 8, 2)[:, 4:7, 1]
    previous = data.qpos[:18].reshape(2, 9)[:, :7].copy()

    def fail(reason):
        reasons.setdefault(reason, phase)

    dwell = {}
    hold_forces = {}
    high = 0.0
    launched = False
    landed = False
    for phase, seconds, left, right, gl, gr in PHASES:
        steps = round(seconds / dt)
        last = jaws.copy()
        good = 0
        sum_force = 0.0
        min_height = np.inf
        for k in range(1, steps + 1):
            t = k / steps
            b = t**3 * (10 - 15 * t + 6 * t * t)
            jaws = last + b * (np.array([gl, gr]) - last)
            ref = np.array([interp(paths[left], b), interp(paths[right], b)])
            # Rate-limit the wrist reference. External contact can still back-drive a joint.
            delta = np.deg2rad(1000.0) * dt
            ref[:, 4:7] = previous[:, 4:7] + np.clip(ref[:, 4:7] - previous[:, 4:7], -delta, delta)
            previous = ref
            drive(model, data, ref, jaws)
            touch, fz, bench, other, crossed = monitor.read(model, data)
            h = load.xpos[2] - initial[2]
            high = max(high, h)
            np.maximum(peak, abs(data.actuator_force.reshape(2, 8)[:, 4:7]), out=peak)
            np.maximum(speed, abs(data.qvel[:18].reshape(2, 9)[:, 4:7]), out=speed)
            np.maximum(grip_peak, abs(data.actuator_force.reshape(2, 8)[:, 7]), out=grip_peak)
            q = data.qpos[:18].reshape(2, 9)
            if np.any(q[:, :7] < limits[:, :7, 0] - 0.001) or np.any(
                q[:, :7] > limits[:, :7, 1] + 0.001
            ):
                fail("手臂关节越限")
            if np.any(speed > np.deg2rad(1000)):
                fail("腕部超速")
            if np.any(peak > wrist_caps + 1e-8):
                fail("腕部力矩超额定值")
            if crossed:
                fail("双臂碰撞")
            if other:
                fail("工件发生非预期接触")
            if phase == "左手抬起" and h > 0.003 and not bench:
                launched = True
            if phase == "右手放下" and bench:
                landed = True
            if launched and not landed:
                flight_steps += 1
                bilateral_steps += int(touch[:2].all() or touch[2:].all())
                if bench or not touch.any():
                    fail("空中支撑中断")
            if phase == "右手搬运" and touch[:2].any():
                fail("搬运时左手仍接触")
            if phase in ("左手独持", "右手独持"):
                i = int(phase == "右手独持")
                flags = touch.reshape(2, 2)
                if flags[i].all() and not flags[1 - i].any() and not bench and h >= 0.05:
                    good += 1
                sum_force += fz[i]
                min_height = min(min_height, h)
            if phase == "右手夹紧" and t > 0.95 and not touch.all():
                fail("交接时四指未同时接触")
            if phase == "右手撤离" and t > 0.8 and (not bench or touch.any()):
                fail("未在台面释放")
            yield phase, h, touch
        if phase in ("左手独持", "右手独持"):
            min_hold_height[phase] = round(1000 * min_height, 2)
            dwell[phase] = round(good * dt, 4)
            hold_forces[phase] = round(sum_force / steps, 4)
            if good < steps:
                fail("未完成" + phase)
    mj.mj_forward(model, data)
    err = np.linalg.norm(load.xpos - goal) * 1000
    angle = np.rad2deg(2 * np.arccos(np.clip(abs(load.xquat[0]), 0, 1)))
    if not launched or not landed:
        fail("未完成起落")
    if err > 5 or angle > 3 or np.linalg.norm(data.joint("load_free").qvel[:3]) > 0.002:
        fail("放置误差超限")
    if np.any(data.warning.number):
        fail("求解器警告")
    return dict(
        pads=bool(model.geom("left_link_fingerdrive_contact_pad").contype[0]),
        initial_offset_x_mm=round(offset_mm, 3),
        mass_g=round(model.body_mass[monitor.load] * 1000, 5),
        passed=not reasons,
        failures=reasons,
        peak_height_mm=round(high * 1000, 2),
        solo_s=dwell,
        min_solo_height_mm=min_hold_height,
        mean_solo_support_N=hold_forces,
        peak_gripper_Nm=grip_peak.round(4).tolist(),
        airborne_bilateral_pct=round(100 * bilateral_steps / max(1, flight_steps), 2),
        placement_error_mm=round(err, 3),
        orientation_error_deg=round(angle, 2),
        peak_wrist_Nm=peak.round(5).tolist(),
        peak_wrist_deg_s=np.rad2deg(speed).round(2).tolist(),
    )


def finish(gen):
    while True:
        try:
            next(gen)
        except StopIteration as end:
            return end.value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass", nargs="+", type=float)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--pads", action="store_true", help="enable hypothetical flat finger pads")
    parser.add_argument(
        "--offset-mm", type=float, default=0.0, help="initial object X offset in mm"
    )
    args = parser.parse_args()
    if not args.mass:
        from handoff_panel import main

        main(pads=args.pads, offset_mm=args.offset_mm)
    else:
        rows = []
        paths = None
        for mass in args.mass:
            model, data, paths = start(mass, paths, args.pads, args.offset_mm)
            row = finish(replay(model, data, paths))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
        if args.json:
            args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
