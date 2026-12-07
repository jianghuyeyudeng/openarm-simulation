"""Contact-driven pick and place for the modified OpenArm. Units are SI."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import threading
import time

import mujoco
import numpy as np

SCENE = Path(__file__).with_name("grasp.xml")
# Waypoints in grasp.xml contain four arm angles and three local wrist angles, in radians.
PHASES = [
    ("approach", 3.2, "pick", .35),
    ("close", 1.2, "pick", 0),
    ("lift", 3.2, "above_pick", 0),
    ("hold", 1.0, "above_pick", 0),
    ("transfer", 3.5, "above_place", 0),
    ("lower", 3.2, "place", 0),
    ("release", 1.2, "place", .35),
    ("retreat", 3.2, "above_place", .35),
]


def contacts(model, data, cube_id):
    """Collect only bodies exerting positive normal force on the cube."""
    sources = set()
    force = np.zeros(6)
    for index, contact in enumerate(data.contact):
        a, b = contact.geom
        if cube_id not in (a, b):
            continue
        mujoco.mj_contactForce(model, data, index, force)
        if force[0] > 1e-6:
            geom = b if a == cube_id else a
            body = model.body(model.geom_bodyid[geom]).name
            sources.add(model.geom(geom).name if body == 'world' else body)
    return sources


def record_video(stack, model, path):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    render = stack.enter_context(mujoco.Renderer(model, height=352, width=544))
    path.parent.mkdir(exist_ok=True, parents=True)
    writer = imageio_ffmpeg.write_frames(str(path), (1088, 448), fps=25,
                                          codec="libx264", output_params=["-crf", "19"])
    writer.send(None)
    stack.callback(writer.close)
    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()
    title, small = font(21), font(16)

    def frame(data, phase, height, bilateral):
        panel = Image.new("RGB", (1088, 448), (26, 36, 43))
        for i, cam in enumerate(("overview", "grasp")):
            render.update_scene(data, camera=cam)
            panel.paste(Image.fromarray(render.render()), (i * 544, 0))
        pen = ImageDraw.Draw(panel)
        pen.text((17, 361), "OpenArm  /  " + phase.upper(), font=title, fill="white")
        pen.text((17, 388), f"Simulation time   {data.time:05.2f} s", font=small, fill="#b7c9ce")
        pen.text((559, 362), f"Cube lift   {height*1000:5.1f} mm", font=title, fill="white")
        pen.text((559, 389), "Both fingers in contact   " + ("YES" if bilateral else "NO"),
                 font=small, fill="#b7c9ce")
        wrist = np.rad2deg(data.qpos[4:7])
        arm = np.rad2deg(data.qpos[:4])
        pen.text((17, 417), "   ".join(f"J{i+1} {a:+.1f}°" for i, a in enumerate(arm)),
                 font=small, fill="white")
        pen.text((559, 417), "Wrist   " + "   ".join(f"{axis} {a:+.1f}°" for axis, a in zip("XYZ", wrist)),
                 font=small, fill="white")
        writer.send(np.asarray(panel))
    return frame


def simulate(stack, args):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    mujoco.mj_forward(model, data)
    cube = model.body("cube").id
    cube_geom = model.geom("cube").id
    reference_z = data.xpos[cube, 2]
    goal_xy = data.geom("destination").xpos[:2].copy()
    fingers = {"link_fingerdrive", "link_fingerfollow"}
    video = record_video(stack, model, args.video) if args.video else None
    viewer = None
    if args.viewer:
        import mujoco.viewer as mj_viewer
        existing_threads = set(threading.enumerate())
        viewer = mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        # The passive viewer closes asynchronously. Finish its GL teardown before Python exits.
        for thread in set(threading.enumerate()) - existing_threads:
            if thread.daemon:
                stack.callback(thread.join)
        stack.callback(viewer.close)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.camera("overview").id
    dt = model.opt.timestep
    peak_lift = peak_speed = 0.0
    peak_torque = np.zeros(7)
    names = ("J1", "J2", "J3", "J4", "wrist_x", "wrist_y", "wrist_z", "drive", "follow")
    minima = data.qpos[:9].copy()
    maxima = minima.copy()
    joint_ranges = model.jnt_range[:9]
    speed_caps = np.array([16.755, 16.755, 5.4454, 5.4454, *([np.deg2rad(1000)] * 3), 5, 5])
    speeds_ok = True
    mimic_error = 0.0
    target = data.qpos[:7].copy()
    opening = data.ctrl[7]
    hold_min = np.inf
    hold_time = 0.
    transfer_ok = released = continuous_grasp = True
    left_pickup = reached_destination = False
    clock_start = time.monotonic()
    step = 0
    for phase, seconds, waypoint, end_opening in PHASES:
        start = target.copy()
        start_opening = opening
        end = model.key(waypoint).qpos[:7]
        steps = round(seconds / dt)
        for k in range(1, steps + 1):
            u = k / steps
            blend = u**3 * (10 - 15*u + 6*u*u)
            target = start + blend * (end - start)
            opening = start_opening + blend * (end_opening - start_opening)
            data.ctrl[:4] = (data.qfrc_bias[:4] + 220 * (target[:4] - data.qpos[:4])
                             - 9 * data.qvel[:4])
            data.ctrl[4:7] = data.qfrc_bias[4:7] + 60 * (target[4:7] - data.qpos[4:7]) - 2.2 * data.qvel[4:7]
            data.ctrl[7] = opening
            mujoco.mj_step(model, data)
            sources = contacts(model, data, cube_geom)
            height = data.xpos[cube, 2] - reference_z
            bilateral = fingers <= sources
            free_grasp = sources == fingers
            peak_lift = max(peak_lift, height)
            peak_speed = max(peak_speed, np.max(np.abs(data.qvel[:4])))
            np.maximum(peak_torque, np.abs(data.actuator_force[:7]), out=peak_torque)
            mimic_error = max(mimic_error, abs(data.qpos[7] + data.qpos[8]))
            np.minimum(minima, data.qpos[:9], out=minima)
            np.maximum(maxima, data.qpos[:9], out=maxima)
            speeds_ok &= bool(np.all(np.abs(data.qvel[:9]) <= speed_caps))
            if phase == "lift" and "pickup" not in sources:
                left_pickup = True
            if phase == "lower" and "destination" in sources:
                reached_destination = True
            if left_pickup and not reached_destination:
                continuous_grasp &= bilateral
            if phase == "hold":
                hold_min = min(hold_min, height)
                if free_grasp and height >= .06:
                    hold_time += dt
            if phase == "transfer":
                transfer_ok &= free_grasp and height >= .06
            if phase == "retreat" and u >= .5:
                released &= sources == {"destination"}
            step += 1
            if video and step % round(1 / (25 * dt)) == 0:
                video(data, phase, height, bilateral)
            if viewer and step % 8 == 0:
                if not viewer.is_running():
                    raise KeyboardInterrupt
                viewer.sync()
                time.sleep(max(0, clock_start + data.time - time.monotonic()))
    mujoco.mj_forward(model, data)
    xy_error = np.linalg.norm(data.xpos[cube, :2] - goal_xy)
    final_speed = np.linalg.norm(data.joint("cube_free").qvel[:3])
    spans = np.rad2deg(maxima - minima)
    limits_ok = bool(np.all(minima >= joint_ranges[:, 0]) and np.all(maxima <= joint_ranges[:, 1]))
    all_moved = np.min(spans) > 5
    passed = (left_pickup and reached_destination and continuous_grasp
              and hold_time >= .999 and transfer_ok and released and xy_error <= .005
              and abs(data.xpos[cube, 2] - reference_z) < .001 and final_speed < .002
              and mimic_error < .005 and limits_ok and speeds_ok and all_moved and not np.any(data.warning.number))
    return dict(passed=bool(passed), peak_lift_mm=round(peak_lift*1000, 2),
                min_hold_lift_mm=round(hold_min*1000, 2), verified_hold_s=round(hold_time, 3),
                bilateral_contact_until_landing=bool(continuous_grasp and left_pickup and reached_destination),
                transfer_supported_only_by_fingers=bool(transfer_ok),
                final_supported_only_by_destination=bool(released),
                horizontal_displacement_mm=round(np.linalg.norm(data.xpos[cube, :2]
                                                    - model.body("cube").pos[:2])*1000, 2),
                placement_xy_error_mm=round(xy_error*1000, 2),
                final_linear_speed_mm_s=round(final_speed*1000, 3),
                joint_peak_to_peak_deg=dict(zip(names, spans.round(2))),
                measured_range_deg=dict(zip(names, np.rad2deg(np.column_stack([minima, maxima])).round(2).tolist())),
                all_joints_moved=bool(all_moved), angle_limits_respected=limits_ok,
                speed_limits_respected=speeds_ok,
                peak_arm_speed_rad_s=round(peak_speed, 4),
                peak_arm_torque_Nm=round(peak_torque.max(), 3),
                peak_mimic_error_deg=round(np.rad2deg(mimic_error), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="show a real-time MuJoCo window")
    parser.add_argument("--video", type=Path, help="save a two-camera MP4")
    args = parser.parse_args()
    with ExitStack() as stack:
        result = simulate(stack, args)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
