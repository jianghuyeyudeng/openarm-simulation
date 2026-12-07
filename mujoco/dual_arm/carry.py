"""Mirrored, contact-driven cooperative lifting and transfer. Positions use SI units."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SCENE = Path(__file__).with_name("carry.xml")
SIDES = ("left", "right")
JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "wrist_x", "wrist_y",
          "wrist_z", "gripper_drive_joint", "gripper_follow_joint")
KP = np.array([240, 240, 240, 240, 68, 68, 68])
KD = np.array([9, 9, 9, 9, 2.4, 2.4, 2.4])
PHASES = (
    ("approach", 2.8, "approach", .35), ("close", 1.4, "pick", 0.),
    ("lift", 3.0, "lift", 0.), ("hold", 1.0, "high", 0.),
    ("transfer", 3.4, "transfer", 0.), ("lower", 3.0, "lower", 0.),
    ("release", 1.3, "placed", .35), ("retreat", 2.8, "retreat", .35),
)


@dataclass(frozen=True)
class Settings:
    mass_g: float = 200.
    torque_nm: float = .65
    friction: float = .9
    lift_mm: float = 72.
    transfer_mm: float = 80.
    hold_s: float = 1.


def load_model(settings, scene=SCENE, *, model=None):
    if model is None:
        model = mj.MjModel.from_xml_path(str(scene))
    load = model.body("load").id
    ratio = settings.mass_g / (1000 * model.body_mass[load])
    if not np.isclose(ratio, 1):
        model.body_mass[load] *= ratio
        model.body_inertia[load] *= ratio
        mj.mj_setConst(model, mj.MjData(model))
    for side in SIDES:
        model.actuator(side + "_grip").forcerange[:] = [-settings.torque_nm, settings.torque_nm]
        # At equal contact priority MuJoCo combines sliding friction using the maximum.
        handle = model.geom(side + "_handle")
        handle.friction[0] = min(handle.friction[0], settings.friction)
    for i in range(model.ngeom):
        if "_contact_" in model.geom(i).name:
            model.geom_friction[i, 0] = settings.friction
    pickup = model.site("pickup").pos
    dest = model.site("destination").pos
    dest[0] = pickup[0] - settings.transfer_mm / 1000
    return model


def drive(model, data, reference, opening):
    q = data.qpos[:18].reshape(2, 9)
    dq = data.qvel[:18].reshape(2, 9)
    ctrl = data.ctrl.reshape(2, 8)
    bias = data.qfrc_bias[:18].reshape(2, 9)
    ctrl[:, :7] = bias[:, :7] + KP * (reference - q[:, :7]) - KD * dq[:, :7]
    ctrl[:, 7] = opening
    mj.mj_step(model, data)


def ready(model, paths):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("pick").id)
    data.qpos[:18].reshape(2, 9)[:, :7] = paths["approach"][0]
    mj.mj_forward(model, data)
    return data


def plan(model, lift_mm=72.):
    """Solve a level rigid-object path for the left TCP; reflected coordinates drive the right."""
    work = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, work, model.key("pick").id)
    mj.mj_forward(model, work)
    tcp = work.site("left_tcp")
    start = tcp.xpos.copy()
    orientation = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
    travel = work.site("destination").xpos - work.site("pickup").xpos
    lift = np.array([0., 0., lift_mm / 1000])
    limits = model.jnt_range[:7]
    seed = work.qpos[:7].copy()

    def segment(offset_a, offset_b, roll_a, roll_b):
        nonlocal seed
        angles = []
        for t in np.linspace(0, 1, 13):
            goal = start + offset_a + t * (offset_b - offset_a)
            roll = roll_a + t * (roll_b - roll_a)

            def residual(q):
                work.qpos[:7] = q
                mj.mj_kinematics(model, work)
                rot = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
                return np.r_[tcp.xpos - goal, .2 * (rot.inv() * orientation).as_rotvec(),
                             .025 * (q[2] - roll)]

            solution = least_squares(residual, seed, bounds=(limits[:, 0] + .005, limits[:, 1] - .005),
                                     ftol=1e-12, xtol=1e-12, gtol=1e-12)
            if np.linalg.norm(solution.fun) > 1e-6:
                raise ValueError(f"Unreachable cooperative grasp waypoint at {goal}")
            seed = solution.x
            angles.append(seed)
        return np.array(angles)

    zero = np.zeros(3)
    up = segment(zero, lift, seed[2], .28)
    across = segment(lift, lift + travel, .28, -.12)
    down = segment(lift + travel, travel, -.12, -.18)
    return dict(approach=up[::-1], pick=up[:1], lift=up, high=up[-1:],
                transfer=across, lower=down, placed=down[-1:], retreat=down[::-1])


class ContactMonitor:
    def __init__(self, model):
        self.load = model.body("load").id
        self.bench = model.geom("bench").id
        self.robot = {}
        self.expected = {}
        for g in range(model.ngeom):
            body = model.body(model.geom_bodyid[g]).name
            for i, side in enumerate(SIDES):
                if body.startswith(side + "_"):
                    self.robot[g] = i
                for k, finger in enumerate(("link_fingerdrive", "link_fingerfollow")):
                    if body == f"{side}_{finger}":
                        for part in range(model.ngeom):
                            name = model.geom(part).name
                            if name == side + "_handle" or name.startswith(side + "_handle_"):
                                self.expected[(g, part)] = 2*i + k
        self.contact_force = np.empty(6)

    def read(self, model, data):
        touch = np.zeros(4, dtype=bool)
        vertical = np.zeros(2)
        on_bench = other = crossed = False
        for n, c in enumerate(data.contact):
            a, b = map(int, c.geom)
            mj.mj_contactForce(model, data, n, self.contact_force)
            if self.contact_force[0] <= 1e-6:
                continue
            if a in self.robot and b in self.robot and self.robot[a] != self.robot[b]:
                crossed = True
            if model.geom_bodyid[b] == self.load:
                g, part, sign = a, b, 1.
            elif model.geom_bodyid[a] == self.load:
                g, part, sign = b, a, -1.
            else:
                continue
            if g == self.bench:
                on_bench = True
            elif (g, part) in self.expected:
                finger = self.expected[g, part]
                touch[finger] = True
                vertical[finger // 2] += sign * (c.frame.reshape(3, 3)[:, 2] @ self.contact_force[:3])
            else:
                other = True
        return touch, vertical, on_bench, other, crossed


def video_writer(stack, model, path):
    from PIL import Image, ImageDraw, ImageFont
    import imageio_ffmpeg

    renderer = stack.enter_context(mj.Renderer(model, width=640, height=432))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(path), (1280, 512), fps=25, codec="libx264",
                                         output_params=["-crf", "19"])
    writer.send(None)
    stack.callback(writer.close)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    def draw(data, phase, height, touch):
        panel = Image.new("RGB", (1280, 512), "#192932")
        for i, name in enumerate(("overview", "grasp")):
            renderer.update_scene(data, camera=name)
            panel.paste(Image.fromarray(renderer.render()), (i*640, 0))
        pen = ImageDraw.Draw(panel)
        pen.text((18, 442), "OpenArm  /  " + phase.upper(), font=font, fill="white")
        pen.text((18, 476), f"Time   {data.time:.2f} s", font=font, fill="#bdcdd0")
        pen.text((660, 442), f"Load lift   {height*1000:.1f} mm", font=font, fill="white")
        pen.text((660, 476), f"Fingers in contact     L   {sum(touch[:2])}/2       R   {sum(touch[2:])}/2",
                 font=font, fill="#bdcdd0")
        writer.send(np.asarray(panel))
    return draw


def trial(model, data, paths, settings):
    """Yield phase, lift and finger contacts after each physics step; return the final metrics."""
    q = data.qpos[:18].reshape(2, 9)
    dq = data.qvel[:18].reshape(2, 9)
    monitor = ContactMonitor(model)
    load_pos = data.body("load").xpos
    initial = load_pos.copy()
    target = initial + data.site("destination").xpos - data.site("pickup").xpos
    minima, maxima = q.copy(), q.copy()
    limits = model.jnt_range[:18].reshape(2, 9, 2)
    speeds = np.array([16.755, 16.755, 5.4454, 5.4454, *([np.deg2rad(1000)] * 3), 5., 5.])
    opening = .35
    dt = model.opt.timestep
    hold_time = peak_lift = max_mimic_error = 0.
    min_hold = np.inf
    load_shares = np.zeros(2)
    flight_ok = released = speeds_ok = True
    took_off = landed = collision = unexpected = False
    for phase, seconds, path_name, grip in PHASES:
        if phase == "hold":
            seconds = settings.hold_s
        path = paths[path_name]
        opening_start = opening
        steps = round(seconds / dt)
        for k in range(1, steps+1):
            t = k / steps
            blend = t**3 * (10 - 15*t + 6*t*t)
            u = blend * (len(path)-1)
            index = min(int(u), len(path)-1)
            reference = path[index] + (u-index)*(path[min(index+1,len(path)-1)]-path[index])
            opening = opening_start + blend * (grip-opening_start)
            drive(model, data, reference, opening)
            touch, force_z, on_bench, other, crossed = monitor.read(model, data)
            height = load_pos[2]-initial[2]
            peak_lift = max(peak_lift, height)
            np.minimum(minima, q, out=minima)
            np.maximum(maxima, q, out=maxima)
            max_mimic_error = max(max_mimic_error, np.max(abs(q[:, 7] + q[:, 8])))
            speeds_ok &= bool(np.all(abs(dq) <= speeds))
            collision |= crossed
            unexpected |= other
            if phase == "lift" and height > .002 and not on_bench:
                took_off = True
            if phase == "lower" and on_bench:
                landed = True
            if took_off and not landed:
                flight_ok &= bool(touch.all() and not on_bench)
            if phase == "hold":
                min_hold = min(min_hold, height)
                load_shares += force_z * dt
                if height >= (5/6) * settings.lift_mm / 1000 and touch.all() and not on_bench:
                    hold_time += dt
            if phase == "retreat" and t >= .5:
                released &= bool(on_bench and not touch.any())
            yield phase, height, touch
    mj.mj_forward(model, data)
    err = np.linalg.norm(load_pos[:2]-target[:2])
    velocity = np.linalg.norm(data.joint("load_free").qvel[:3])
    angle = np.rad2deg(2*np.arccos(np.clip(abs(data.body("load").xquat[0]),0,1)))
    excursions = np.rad2deg(maxima-minima)
    limits_ok = bool(np.all(minima >= limits[:,:,0]) and np.all(maxima <= limits[:,:,1]))
    weight = model.body_mass[monitor.load]*abs(model.opt.gravity[2])
    shares = load_shares / (settings.hold_s * weight)
    task_ok = (took_off and landed and flight_ok and released and hold_time >= settings.hold_s - dt/2
              and not collision and not unexpected and limits_ok and speeds_ok and err < .005
              and velocity < .002 and abs(load_pos[2]-initial[2]) < .001 and angle < 3
              and np.all(shares > .25) and abs(sum(shares)-1) < .05
              and max_mimic_error < .005 and not np.any(data.warning.number))
    return dict(passed=bool(task_ok and np.min(excursions) > 5), task_passed=bool(task_ok), mass_kg=float(model.body_mass[monitor.load]),
                peak_lift_mm=round(1000*peak_lift,2), min_hold_lift_mm=round(1000*min_hold,2),
                hold_s=round(hold_time,3), hold_weight_share_pct=dict(zip(SIDES,(100*shares).round(2))),
                horizontal_travel_mm=round(1000*np.linalg.norm(load_pos[:2]-initial[:2]),2),
                placement_xy_error_mm=round(1000*err,2), placement_angle_error_deg=round(angle,2),
                final_speed_mm_s=round(1000*velocity,3), four_finger_contact_in_flight=bool(took_off and landed and flight_ok),
                released_on_bench=bool(released), arm_to_arm_contact=bool(collision),
                unexpected_load_contact=bool(unexpected), joint_limits_ok=limits_ok, speed_limits_ok=bool(speeds_ok),
                max_mimic_error_deg=round(np.rad2deg(max_mimic_error),3),
                joint_excursion_deg={side:dict(zip(JOINTS,excursions[i].round(2))) for i,side in enumerate(SIDES)})


def run(stack, viewer_mode=False, video=None):
    settings = Settings()
    model = load_model(settings)
    paths = plan(model, settings.lift_mm)
    data = ready(model, paths)
    draw = video_writer(stack, model, video) if video else None
    viewer = None
    if viewer_mode:
        import mujoco.viewer
        before = set(threading.enumerate())
        viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True)
        for thread in set(threading.enumerate()) - before:
            if thread.daemon:
                stack.callback(thread.join)
        stack.callback(viewer.close)
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.camera("overview").id

    steps = trial(model, data, paths, settings)
    wall = time.monotonic()
    dt = model.opt.timestep
    count = 0
    while True:
        try:
            phase, height, touch = next(steps)
        except StopIteration as done:
            return done.value
        count += 1
        if draw and count % round(1 / (25 * dt)) == 0:
            draw(data, phase, height, touch)
        if viewer and count % 8 == 0:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
            time.sleep(max(0., wall + data.time - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--viewer", action="store_true")
    display.add_argument("--panel", action="store_true", help="open the interactive tuning panel")
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if args.panel:
        if args.video:
            parser.error("--video is available for the scripted run")
        from tuning_panel import main as open_panel
        open_panel()
        raise SystemExit(0)
    with ExitStack() as resources:
        result = run(resources, args.viewer, args.video)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
