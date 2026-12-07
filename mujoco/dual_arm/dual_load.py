"""Full dual-arm contact-driven payload relay with two square sockets."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from carry import SIDES, KP, KD, ready, ContactMonitor
from handoff import PHASES as HANDOFF_PHASES, paths_for, interp, finish
from wrist_load import HERE, SOURCE, SOCKET, SEATED, STEEL, ORANGE, box, numbers, quat

PHASES = (*HANDOFF_PHASES[:2], ("左手预承重", 1.0, "pick", "park", 0, 0.35), *HANDOFF_PHASES[2:])
MASSES = (38, *range(100, 1001, 50))


def scene():
    root = ET.parse(SOURCE).getroot()
    root.find("compiler").set("meshdir", str((HERE / "../../meshes").resolve()))
    root.find("option").attrib.update(timestep=".001", iterations="100", tolerance="1e-10")
    draft = mj.MjModel.from_xml_path(str(SOURCE))
    d = mj.MjData(draft)
    mj.mj_resetDataKeyframe(draft, d, 0)
    d.qpos[:18].reshape(2, 9)[:, 7:9] = [SEATED, -SEATED]
    mj.mj_forward(draft, d)
    load = root.find('.//body[@name="load"]')
    for g in load.findall("geom"):
        load.remove(g)
    load_pos = d.body("load").xpos.copy()

    def part(name, pos, size, mass, R=None):
        attrs = dict(mass=str(mass), solref=".003 1", solimp=".98 .995 .001")
        if R is not None:
            attrs["quat"] = quat(R)
            attrs.update(priority="1", friction=".08 .001 .0001")
        box(load, name, pos, size, ORANGE, **attrs)

    for idx, side in enumerate(SIDES):
        mirror = np.diag([1, 1, 1 if idx == 0 else -1])
        b = d.body(side + "_link_ball")
        tool = b.xmat.reshape(3, 3) @ mirror
        socket = b.xpos + tool @ SOCKET
        # Boxes are invariant under reversing their local X axis.
        orientation = tool @ np.diag([np.linalg.det(tool), 1, 1])
        for end in (-1, 1):
            for name, y, hy, gap_x, gap_z in (
                ("seat", 0.0065, 0.0065, 0.01025, 0.00625),
                ("entry", 0.0155, 0.0025, 0.0115, 0.009),
            ):
                for sign in (-1, 1):
                    for axis, vec, size in [
                        ("x", [sign * (gap_x + 0.002), end * y, 0], [0.002, hy, gap_z + 0.004]),
                        ("z", [0, end * y, sign * (gap_z + 0.002)], [gap_x, hy, 0.002]),
                    ]:
                        part(
                            f"{side}_handle_{name}_{end}_{axis}{sign}",
                            socket - load_pos + tool @ vec,
                            size,
                            0.002,
                            orientation,
                        )
        part(side + "_handle", socket - load_pos, [0.01025, 0.0037, 0.00625], 0.008, orientation)
        part(side + "_neck", socket - load_pos + [0.030, 0, 0], [0.022, 0.004, 0.004], 0.015)
        for finger, sign in (("fingerdrive", 1), ("fingerfollow", -1)):
            name = f"{side}_link_{finger}"
            jaw = root.find(f'.//body[@name="{name}"]')
            jaw_rot = d.body(name).xmat.reshape(3, 3)
            moments = []
            for kind, vec, half in [
                ("pin", [0, sign * 0.016, 0], [0.010, 0.0065, 0.006]),
                ("pin_pilot", [0, sign * 0.0065, 0], [0.008, 0.0031, 0.004]),
                ("shank", [0, sign * 0.024, -0.014], [0.006, 0.0025, 0.020]),
            ]:
                center = jaw_rot.T @ (socket + tool @ vec - d.body(name).xpos)
                rot = jaw_rot.T @ orientation
                box(
                    jaw,
                    name + "_" + kind,
                    center,
                    half,
                    STEEL,
                    quat=quat(rot),
                    mass="0",
                    solref=".003 1",
                    solimp=".98 .995 .001",
                    friction=".9 .003 .0001",
                )
                h = np.asarray(half)
                mass = 8 * np.prod(h) * 2700
                moments.append((mass, center, rot @ np.diag(mass * (h @ h - h * h) / 3) @ rot.T))
            inert = jaw.find("inertial")
            I = np.fromstring(inert.get("fullinertia"), sep=" ")
            xx, yy, zz, xy, xz, yz = I
            moments.append(
                (
                    float(inert.get("mass")),
                    np.fromstring(inert.get("pos"), sep=" "),
                    np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]),
                )
            )
            total = sum(m for m, _, _ in moments)
            com = sum(m * p for m, p, _ in moments) / total
            I = sum(
                J + m * ((p - com) @ (p - com) * np.eye(3) - np.outer(p - com, p - com))
                for m, p, J in moments
            )
            inert.attrib.update(
                mass=str(total),
                pos=numbers(com),
                fullinertia=numbers([*I.diagonal(), I[0, 1], I[0, 2], I[1, 2]]),
            )
    part("bridge", [0.084, 0, -0.00244], [0.007, 0.076, 0.005], 0.09)
    part("ballast", [0.084, 0, 0], [0.028, 0.026, 0.017], 0.80)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def start(mass, paths=None):
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("质量必须是正数，单位为 g")
    m = scene()
    b = m.body("load").id
    scale = mass / (m.body_mass[b] * 1000)
    m.body_mass[b] *= scale
    m.body_inertia[b] *= scale
    mj.mj_setConst(m, mj.MjData(m))
    if paths is None:
        paths = paths_for(m)
    d = ready(m, paths)
    d.qpos[9:16] = paths["park"][0]
    mj.mj_forward(m, d)
    return m, d, paths


def align_receiver(m, d, paths):
    work = mj.MjData(m)
    work.qpos[:] = d.qpos
    work.qpos[9:16] = paths["high"][0]
    mj.mj_kinematics(m, work)
    tcp = work.site("right_tcp")
    initial = m.key("pick").qpos[18:21] + [0, 0, 0.06]
    load = d.body("load")
    R = load.xmat.reshape(3, 3)
    goal = load.xpos + R @ (tcp.xpos - initial)
    orient = Rotation.from_matrix(R @ tcp.xmat.reshape(3, 3))
    seed = work.qpos[9:16].copy()

    def residual(q):
        work.qpos[9:16] = q
        mj.mj_kinematics(m, work)
        rot = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
        return np.r_[tcp.xpos - goal, 0.18 * (rot.inv() * orient).as_rotvec(), 0.0002 * (q - seed)]

    lim = m.jnt_range[9:16]
    sol = least_squares(residual, seed, bounds=(lim[:, 0] + 0.001, lim[:, 1] - 0.001), gtol=1e-12)
    return sol.x - seed


def replay(m, d, paths):
    monitor = ContactMonitor(m)
    # Only the pin surfaces are allowed to carry the workpiece.
    monitor.expected = {
        pair: idx for pair, idx in monitor.expected.items() if "_pin" in m.geom(pair[0]).name
    }
    load = d.body("load")
    mass = m.body_mass[load.id]
    weight = mass * abs(m.opt.gravity[2])
    origin = load.xpos.copy()
    dt = m.opt.timestep
    jaws = np.array([0.35, 0.35])
    peak = np.zeros((2, 8))
    speeds = np.zeros((2, 9))
    sat = np.zeros((2, 8))
    caps = np.array(caps_for(m))
    limits = m.jnt_range[:18].reshape(2, 9, 2)
    reasons = {}

    def fail(reason):
        reasons.setdefault(reason, phase)

    jac = np.empty((3, m.nv))
    align = np.zeros(7)
    nominal = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, nominal, 0)
    mj.mj_forward(m, nominal)
    relative = []
    for side in SIDES:
        b = nominal.body(side + "_link_ball")
        relative.append(
            (
                b.xmat.reshape(3, 3).T @ (nominal.geom(side + "_handle").xpos - b.xpos),
                b.xmat.reshape(3, 3).T.copy(),
            )
        )
    slip = np.zeros(2)
    tilt = np.zeros(2)
    dwell = np.zeros(2)
    normal = np.zeros(2)
    lifted = landed = False
    airborne = both_grip = any_grip = 0
    ballast = d.geom("ballast")
    half = m.geom("ballast").size
    table_top = d.geom("bench").xpos[2] + m.geom("bench").size[2]
    obstacles = {
        m.geom(i).id
        for i in range(m.ngeom)
        if m.geom(i).name in ("floor", "bench") or m.geom(i).name.startswith("leg_")
    }
    force_buffer = np.empty(6)
    max_support_gap = current_gap = 0
    both_seated = True
    minheight = np.full(2, np.inf)
    high = 0.0
    q = d.qpos[:18].reshape(2, 9)
    dq = d.qvel[:18].reshape(2, 9)
    qmin = q.copy()
    qmax = q.copy()
    for phase, seconds, left, right, gl, gr in PHASES:
        if phase == "右手接近":
            align = align_receiver(m, d, paths)
        last = jaws.copy()
        steps = round(seconds / dt)
        for k in range(1, steps + 1):
            t = k / steps
            b = t**3 * (10 - 15 * t + 6 * t * t)
            jaws = last + b * (np.array([gl, gr]) - last)
            ref = np.array([interp(paths[left], b), interp(paths[right], b)])
            if phase == "右手接近":
                ref[1] += b * align
            elif phase in ("右手夹紧", "左手松开", "左手撤离", "左手避让", "右手独持"):
                ref[1] += align
            elif phase == "右手搬运":
                ref[1] += (1 - b) * align
            share = np.zeros(2)
            if phase == "左手预承重":
                share[0] = b
            if phase == "左手抬起":
                share[0] = 1
            if phase in ("左手独持", "右手接近", "右手夹紧"):
                share[0] = 1
            if phase == "左手松开":
                u = min(1.0, t / 0.45)
                share_right = u * u * (3 - 2 * u)
                share[:] = [1 - share_right, share_right]
                u = np.clip((t - 0.45) / 0.55, 0, 1)
                jaws[0] = gl * u * u * (3 - 2 * u)
            if phase == "右手松开":
                u = np.clip((t - 0.4) / 0.6, 0, 1)
                jaws[1] = gr * u * u * (3 - 2 * u)
            if phase in ("左手撤离", "左手避让", "右手独持", "右手搬运", "右手放下"):
                share[1] = 1
            if phase == "右手松开":
                share[1] = max(0.0, 1 - t / 0.4)
            torque = d.qfrc_bias[:18].reshape(2, 9)[:, :7] + KP * (ref - q[:, :7]) - KD * dq[:, :7]
            for i in np.flatnonzero(share):
                mj.mj_jac(m, d, jac, None, load.xipos, m.body(SIDES[i] + "_link_ball").id)
                torque[i] += share[i] * weight * jac[2, 9 * i : 9 * i + 7]
            d.ctrl.reshape(2, 8)[:, :7] = torque
            d.ctrl.reshape(2, 8)[:, 7] = jaws
            mj.mj_step(m, d)
            touch, fz, bench, other, crossed = monitor.read(m, d)
            fingers = touch.reshape(2, 2)
            h = load.xpos[2] - origin[2]
            high = max(high, h)
            tau = abs(d.actuator_force.reshape(2, 8))
            np.maximum(peak, tau, out=peak)
            np.maximum(speeds, abs(dq), out=speeds)
            np.minimum(qmin, q, out=qmin)
            np.maximum(qmax, q, out=qmax)
            sat += (tau >= caps - 1e-6) * dt
            if other:
                fail("工件非预期接触")
            if crossed:
                fail("双臂碰撞")
            clearance = ballast.xpos[2] - abs(ballast.xmat.reshape(3, 3)[2]) @ half - table_top
            if phase == "左手抬起" and clearance > 0.002 and not bench:
                lifted = True
            for ci, c in enumerate(d.contact):
                a, cg = map(int, c.geom)
                if (a in obstacles and cg in monitor.robot) or (
                    cg in obstacles and a in monitor.robot
                ):
                    mj.mj_contactForce(m, d, ci, force_buffer)
                    if force_buffer[0] > 1e-6:
                        fail("机械臂触及工作台或地面")
            if phase == "右手放下" and bench:
                landed = True
            if lifted and not landed:
                airborne += 1
                both_grip += int(fingers.all(axis=1).any())
                any_grip += int(touch.any())
                current_gap = 0 if touch.any() else current_gap + 1
                max_support_gap = max(max_support_gap, current_gap)
                if bench or not touch.any():
                    fail("空中支撑中断")
                active = [0] if phase in ("左手抬起", "左手独持", "右手接近", "右手夹紧") else [1]
                if phase == "左手松开":
                    active = [0] if not fingers[1].all() else [1]
                for i in active:
                    body = d.body(SIDES[i] + "_link_ball")
                    rot = body.xmat.reshape(3, 3)
                    handle = d.geom(SIDES[i] + "_handle").xpos
                    slip[i] = max(
                        slip[i],
                        1000 * np.linalg.norm(rot.T @ (handle - body.xpos) - relative[i][0]),
                    )
                    rel = relative[i][1].T @ rot.T @ load.xmat.reshape(3, 3)
                    tilt[i] = max(tilt[i], np.rad2deg(Rotation.from_matrix(rel).magnitude()))
            if phase in ("左手独持", "右手独持"):
                i = int(phase == "右手独持")
                minheight[i] = min(minheight[i], h)
                normal[i] += fz[i] * dt
                if fingers[i].all() and not fingers[1 - i].any() and not bench and h >= 0.050:
                    dwell[i] += dt
            if phase == "右手夹紧" and t > 0.95:
                both_seated &= bool(touch.all() and np.all(abs(q[:, 7] - SEATED) < 0.025))
                if not both_seated:
                    fail("交接时方销未就位")
            if phase == "右手搬运" and fingers[0].any():
                fail("左手未脱开")
            if phase == "右手撤离" and t > 0.8 and (not bench or touch.any()):
                fail("未释放到台面")
            yield phase, h, touch
    mj.mj_forward(m, d)
    target = origin + nominal.site("destination").xpos - nominal.site("pickup").xpos
    error = 1000 * np.linalg.norm(load.xpos - target)
    angle = np.rad2deg(Rotation.from_matrix(load.xmat.reshape(3, 3)).magnitude())
    if not (lifted and landed):
        fail("未完成起落")
    if min(dwell) < 0.8 - dt / 2:
        fail("独立悬持不足")
    if not airborne or max_support_gap:
        fail("离台接触验证失败")
    if max(slip) > 1.5 or max(tilt) > 3:
        fail("相对滑移超限")
    if max(abs(normal / (0.8 * weight) - 1)) > 0.03:
        fail("独持承重不符")
    if error > 5 or angle > 3 or np.linalg.norm(d.joint("load_free").qvel[:3]) > 0.002:
        fail("放置误差超限")
    if np.any(qmin < limits[:, :, 0] - 0.002) or np.any(qmax > limits[:, :, 1] + 0.002):
        fail("关节越限")
    if np.any(speeds > np.array([16.755, 16.755, 5.4454, 5.4454, *[np.deg2rad(1000)] * 3, 5, 5])):
        fail("关节超速")
    if np.any(peak > caps + 1e-6) or np.any(d.warning.number):
        fail("驱动或求解器异常")
    return dict(
        mass_g=round(1000 * mass, 3),
        passed=not reasons,
        failures=reasons,
        placement_error_mm=round(error, 3),
        placement_angle_deg=round(angle, 3),
        solo_s=dwell.round(3).tolist(),
        solo_support_pct=(100 * normal / (weight * 0.8)).round(3).tolist(),
        min_solo_height_mm=(1000 * minheight).round(3).tolist(),
        peak_height_mm=round(1000 * high, 3),
        max_slip_mm=slip.round(4).tolist(),
        max_relative_deg=tilt.round(4).tolist(),
        seated_at_handoff=both_seated,
        airborne_s=round(airborne * dt, 3),
        any_grip_pct=round(100 * any_grip / max(1, airborne), 4),
        max_contact_gap_ms=round(max_support_gap * dt * 1000, 3),
        airborne_bilateral_pct=round(100 * both_grip / max(1, airborne), 4),
        peak_Nm=peak.round(4).tolist(),
        saturation_s=sat.round(3).tolist(),
        peak_speed_deg_s=np.rad2deg(speeds).round(3).tolist(),
        excursion_deg=np.rad2deg(qmax - qmin).round(3).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", action="store_true", help=f"run all {len(MASSES)} mass levels")
    mode.add_argument("--mass", nargs="+", type=float, help="object masses in grams")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.suite and not args.mass:
        from handoff_panel import HandoffWindow, tk

        class FullArmWindow(HandoffWindow):
            def submit(self, event=None):
                if self.entry.get().strip().lower() == "suite":
                    self.entry.delete(0, "end")
                    self.write("> suite")
                    self.prepare(MASSES[0])
                    self.queue.clear()
                    self.queue.extend(MASSES[1:])
                    self.running = True
                    return
                super().submit(event)

        root = tk.Tk()
        window = FullArmWindow(root, build=start, experiment=replay, initial_mass=500)
        root.title("OpenArm · 完整双臂负载试验")
        window.write(f"输入 suite 运行全部 {len(MASSES)} 次，或输入 run 1000 运行 1 kg 接力。")
        root.mainloop()
        return
    rows = []
    paths = None
    for mass in MASSES if args.suite else args.mass:
        m, d, paths = start(mass, paths)
        row = finish(replay(m, d, paths))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        rows.append(row)
    if args.json:
        args.json.write_text(
            json.dumps(
                dict(
                    mujoco=mj.__version__,
                    timestep_s=m.opt.timestep,
                    sides=list(SIDES),
                    torque_order=["J1", "J2", "J3", "J4", "wrist_x", "wrist_y", "wrist_z", "grip"],
                    torque_caps_Nm=caps_for(m),
                    trials=rows,
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )


def caps_for(m):
    caps = m.actuator_ctrlrange.reshape(2, 8, 2)[:, :, 1].copy()
    caps[:, 7] = m.actuator_forcerange.reshape(2, 8, 2)[:, 7, 1]
    return caps.tolist()


if __name__ == "__main__":
    main()
