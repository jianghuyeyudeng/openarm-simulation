"""Rated static wrist-load bench. Lengths in m, actuator torques in N m."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from handoff import finish

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "handoff.xml"
AXES = "xyz"
SOCKET = np.array([-0.02401, 0.00437513, 0.213])
ORIGIN = np.array([0.0, 0.0, 0.52])
DT = 0.001
SEATED = 0.18
STEEL = ".36 .54 .61 1"
ORANGE = ".92 .49 .13 1"


def numbers(values):
    return " ".join(f"{v:.15g}" for v in values)


def quat(matrix):
    return numbers(Rotation.from_matrix(matrix).as_quat(scalar_first=True))


def box(parent, name, pos, half, color, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        pos=numbers(pos),
        size=numbers(half),
        rgba=color,
        **attrs,
    )


def make_model(axis, grams, dt):
    if axis not in ("x", "y", "z") or not np.isfinite(grams) or grams <= 0:
        raise ValueError("轴为 x/y/z，质量为正数，单位 g")
    src = ET.parse(SOURCE).getroot()
    root = ET.Element("mujoco", model="OpenArm wrist rated load bench")
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        eulerseq="XYZ",
        meshdir=str((HERE / "../../meshes").resolve()),
    )
    ET.SubElement(
        root,
        "option",
        timestep=str(dt),
        integrator="implicitfast",
        cone="elliptic",
        iterations="100",
        tolerance="1e-10",
    )
    root.append(src.find("visual"))
    root.append(src.find("default"))
    assets = ET.SubElement(root, "asset")
    ball = src.find('.//body[@name="left_link_ball"]')
    meshes = {g.get("mesh") for g in ball.iter("geom")}
    for entry in src.find("asset"):
        if entry.tag != "mesh" or entry.get("name") in meshes:
            assets.append(entry)
    world = ET.SubElement(root, "worldbody")
    world.append(src.find(".//light"))
    world.append(src.find('.//geom[@name="floor"]'))
    box(world, "pedestal", [-0.115, 0, 0.24], [0.055, 0.065, 0.24], STEEL)
    box(world, "mount", [-0.105, 0, 0.51], [0.05, 0.065, 0.045], STEEL)
    tool = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    qz = np.pi / 2 if axis == "x" else 0.0
    mount = tool @ Rotation.from_rotvec([0.0, 0.0, -qz]).as_matrix()
    # Put the mounting rotation on the fixed parent, outside the three wrist joints.
    frame = ET.SubElement(world, "body", name="test_frame", pos=numbers(ORIGIN), quat=quat(mount))
    ball.attrib = {"name": "left_link_ball"}
    frame.append(ball)
    for body in ball.findall("body"):
        unused_pad = next(g for g in body.findall("geom") if g.get("name", "").endswith("_pad"))
        body.remove(unused_pad)
    payload = ET.SubElement(
        world, "body", name="specimen", pos=numbers(ORIGIN + tool @ SOCKET), quat=quat(tool)
    )
    ET.SubElement(payload, "freejoint", name="specimen_free")

    def component(name, pos, size, fraction):
        return box(
            payload,
            name,
            pos,
            size,
            ORANGE,
            mass=str(grams / 1000 * fraction),
            solref=".003 1",
            solimp=".98 .995 .001",
        )

    # Both square pins enter a transverse socket. Opposed blind faces provide a seating stop.
    eccentric = axis == "z"
    socket_fraction = 0.08
    for sign in (-1, 1):
        component(
            f"wall_x_{sign}", [sign * 0.00835, 0, 0], [0.002, 0.018, 0.01035], socket_fraction * 0.2
        )
        component(
            f"wall_z_{sign}", [0, 0, sign * 0.00835], [0.00635, 0.018, 0.002], socket_fraction * 0.2
        )
    component("center_stop", [0, 0, 0], [0.00635, 0.0037, 0.00635], socket_fraction * 0.2)
    if eccentric:
        component("offset_stem", [0, 0.127, 0.014], [0.004, 0.133, 0.004], 0.04)
        component("offset_weight", [0, 0.267, 0.014], [0.026, 0.026, 0.026], 0.88)
    else:
        # Matched changeable weights keep the mass center at the socket, with room
        # for realistic ballast densities even at the largest tested payload.
        for sign in (-1, 1):
            component(f"stem_{sign}", [0, sign * 0.048, 0.014], [0.004, 0.052, 0.004], 0.02)
            component(f"weight_{sign}", [0, sign * 0.100, -0.014 * 0.04 / 0.88], [0.026] * 3, 0.44)
    act = ET.SubElement(root, "actuator")
    for a in src.find("actuator"):
        if a.get("name") in [f"left_wrist_{s}" for s in AXES] + ["left_grip"]:
            act.append(a)
    eq = ET.SubElement(root, "equality")
    eq.append(src.find("equality/joint"))
    ET.SubElement(eq, "weld", name="loading_nest", body1="world", body2="specimen", solref=".003 1")
    # Obtain each jaw's frame at the design closing angle; machine the pins in that frame.
    draft = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(draft)
    d.qpos[:5] = [0, 0, qz, SEATED, -SEATED]
    mj.mj_forward(draft, d)
    for side, sign in (("fingerdrive", 1), ("fingerfollow", -1)):
        name = "left_link_" + side
        jaw = ball.find(f'body[@name="{name}"]')
        b = d.body(name)
        jaw_rot = b.xmat.reshape(3, 3)
        for kind, offset, size in [
            ("pin", [0, sign * 0.013, 0], [0.006, 0.0095, 0.006]),
            ("shank", [0, sign * 0.024, -0.014], [0.006, 0.0025, 0.020]),
        ]:
            pos = jaw_rot.T @ (ORIGIN + tool @ (SOCKET + offset) - b.xpos)
            box(
                jaw,
                side + "_" + kind,
                pos,
                size,
                STEEL,
                quat=quat(jaw_rot.T @ tool),
                mass="0",
                solref=".003 1",
                solimp=".98 .995 .001",
                friction=".9 .003 .0001",
            )
    # Explicit CAD inertias omit the removable inserts; include their masses analytically.
    for body in ball.findall("body"):
        inertial = body.find("inertial")
        center = np.fromstring(inertial.get("pos"), sep=" ")
        old = float(inertial.get("mass"))
        a, b, c, xy, xz, yz = np.fromstring(inertial.get("fullinertia"), sep=" ")
        inertia = np.array([[a, xy, xz], [xy, b, yz], [xz, yz, c]])
        pieces = [(old, center, inertia)]
        for g in body.findall('geom[@type="box"]'):
            h = np.fromstring(g.get("size"), sep=" ")
            volume = 8 * np.prod(h)
            mass = 2700 * volume
            p = np.fromstring(g.get("pos"), sep=" ")
            R = Rotation.from_quat(
                np.fromstring(g.get("quat"), sep=" "), scalar_first=True
            ).as_matrix()
            pieces.append((mass, p, R @ np.diag(mass * (h @ h - h * h) / 3) @ R.T))
        total = sum(piece[0] for piece in pieces)
        com = sum(m * p for m, p, _ in pieces) / total
        I = sum(
            J + m * ((p - com) @ (p - com) * np.eye(3) - np.outer(p - com, p - com))
            for m, p, J in pieces
        )
        inertial.set("mass", str(total))
        inertial.set("pos", numbers(com))
        inertial.set("fullinertia", numbers([*I.diagonal(), I[0, 1], I[0, 2], I[1, 2]]))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, np.array([0.0, 0.0, qz])


def run_trial(axis, grams, dt=DT):
    m, target = make_model(axis, grams, dt)
    d = mj.MjData(m)
    d.qpos[:5] = [*target, SEATED, -SEATED]
    mj.mj_forward(m, d)
    load = m.body("specimen").id
    wrist = d.body("left_link_ball")
    handles = [m.geom(f"{side}_pin").id for side in ("fingerdrive", "fingerfollow")]
    caps = m.actuator_forcerange[:3, 1].copy()
    gravity = m.opt.gravity * m.body_mass[load]

    def load_torque():
        moment = np.cross(d.xipos[load] - wrist.xpos, gravity)
        return -(d.xaxis[:3] @ moment)

    empty_torque = d.qfrc_bias[:3].copy()
    payload_torque = load_torque()
    demand = empty_torque + payload_torque
    limits_ok = bool(np.all(np.abs(demand) <= caps))
    relative_rot = wrist.xmat.reshape(3, 3).T @ d.xmat[load].reshape(3, 3)
    d.qpos[3:5] = [0.46, -0.46]
    mj.mj_forward(m, d)
    nest = m.equality("loading_nest").id
    max_slip = max_rot = max_error = max_speed = 0.0
    peak = np.zeros(3)
    hold_peak = np.zeros(3)
    bilateral = normal_samples = 0
    net_support = 0.0
    external = False
    robot_supported = False
    limit_hit = False
    assisted_hold = False
    warning = False
    saturated = np.zeros(3, int)
    both_seated = False
    fn = np.empty(6)
    release_step = round(0.80 / dt)
    for k in range(round(3.8 / dt)):
        t = k * dt
        closing = t < 0.80
        frac = np.clip((t - 0.80) / 1.0, 0, 1)
        fraction = frac * frac * (3 - 2 * frac)
        stage = "夹指插入" if closing else ("逐步加载" if t < 1.8 else "独立悬持")
        opening = 0.46 * max(0.0, 1 - t / 0.60)
        if k == release_step and both_seated:
            d.eq_active[nest] = False
        d.xfrc_applied[load, :3] = 0 if d.eq_active[nest] else -(1 - fraction) * gravity
        if d.eq_active[nest]:
            fraction = 0.0
        d.ctrl[:3] = (
            d.qfrc_bias[:3] + fraction * load_torque() + 95 * (target - d.qpos[:3]) - 3 * d.qvel[:3]
        )
        d.ctrl[3] = opening
        mj.mj_step(m, d)
        touched = set()
        support = 0.0
        for j, contact in enumerate(d.contact):
            a, b = map(int, contact.geom)
            if load not in m.geom_bodyid[[a, b]]:
                if not closing and 0 in m.geom_bodyid[[a, b]]:
                    mj.mj_contactForce(m, d, j, fn)
                    robot_supported |= bool(fn[0] > 1e-6)
                continue
            other = a if m.geom_bodyid[b] == load else b
            mj.mj_contactForce(m, d, j, fn)
            if fn[0] <= 1e-6:
                continue
            if other in handles:
                touched.add(other)
                support += (1 if other == a else -1) * (contact.frame.reshape(3, 3)[:, 2] @ fn[:3])
            elif not closing:
                external = True
        if k == release_step - 1:
            both_seated = len(touched) == 2
        R = wrist.xmat.reshape(3, 3)
        slip = np.linalg.norm(R.T @ (d.xpos[load] - wrist.xpos) - SOCKET) * 1000
        rot = np.rad2deg(
            Rotation.from_matrix(relative_rot.T @ R.T @ d.xmat[load].reshape(3, 3)).magnitude()
        )
        err = np.max(np.abs(np.rad2deg(d.qpos[:3] - target)))
        tau = abs(d.actuator_force[:3])
        np.maximum(peak, tau, out=peak)
        if not closing:
            limit_hit |= bool(
                np.any(d.qpos[:3] < m.jnt_range[:3, 0] + 0.001)
                or np.any(d.qpos[:3] > m.jnt_range[:3, 1] - 0.001)
            )
            max_slip = max(max_slip, slip)
            max_rot = max(max_rot, rot)
            max_speed = max(max_speed, np.rad2deg(abs(d.qvel[:3])).max())
        if t >= 1.8:
            assisted_hold |= bool(d.eq_active[nest] or np.any(d.xfrc_applied[load]))
            normal_samples += 1
            bilateral += int(len(touched) == 2)
            net_support += support
            np.maximum(hold_peak, tau, out=hold_peak)
            saturated += tau >= caps - 1e-6
            max_error = max(max_error, err)
        warning |= bool(d.warning.number.any())
        yield m, d, stage, slip, err
    support_ratio = net_support / (normal_samples * -gravity[2])
    stable = (
        both_seated
        and not assisted_hold
        and not external
        and bilateral == normal_samples
        and max_slip < 1.0
        and max_rot < 3.0
        and abs(support_ratio - 1) < 0.02
        and not warning
    )
    pose_ok = bool(not limit_hit and not robot_supported and max_error <= 1 and max_speed <= 1000)
    passed = bool(stable and limits_ok and pose_ok)
    return dict(
        axis=axis,
        mass_g=grams,
        dt_ms=dt * 1000,
        passed=passed,
        pose_ok=pose_ok,
        auxiliary_support=assisted_hold,
        bench_contact=robot_supported,
        wrist_stop=limit_hit,
        stable_grasp=bool(stable),
        seated=both_seated,
        other_contact=external,
        bilateral_pct=100 * bilateral / normal_samples,
        support_pct=round(100 * support_ratio, 3),
        max_relative_mm=round(max_slip, 4),
        max_relative_deg=round(max_rot, 4),
        hold_error_deg=round(max_error, 4),
        empty_Nm=empty_torque.round(6).tolist(),
        target_Nm=demand.round(6).tolist(),
        peak_Nm=peak.round(6).tolist(),
        hold_peak_Nm=hold_peak.round(6).tolist(),
        saturated_s=(saturated * dt).round(3).tolist(),
        max_speed_deg_s=round(max_speed, 3),
        effective_arm_m=(abs(payload_torque) / (np.linalg.norm(gravity))).round(6).tolist(),
        rated_target_ok=limits_ok,
        solver_warning=warning,
    )


def suite_cases():
    for axis in AXES:
        masses = (
            [38, 250, 500, 900, 1300, 1340, 1343, 1344, 1350, 1400]
            if axis != "z"
            else [38, 250, 500, 800, 900, 910, 914, 915, 920, 960]
        )
        for grams in masses:
            yield axis, grams, DT
        for grams in masses[5:9]:
            yield axis, grams, DT / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", action="store_true", help="reproduce the complete test matrix")
    group.add_argument("--mass", nargs="+", type=float, help="specimen masses in grams")
    parser.add_argument("--axis", choices=list(AXES), default="x")
    parser.add_argument("--json", type=Path, help="save batch measurements")
    args = parser.parse_args()
    if not args.suite and not args.mass:
        from wrist_load_panel import main

        main()
    else:
        cases = suite_cases() if args.suite else ((args.axis, g, DT) for g in args.mass)
        rows = []
        for axis, grams, dt in cases:
            row = finish(run_trial(axis, grams, dt))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
        if args.json:
            args.json.write_text(
                json.dumps(dict(mujoco=mj.__version__, trials=rows), indent=2) + "\n"
            )
