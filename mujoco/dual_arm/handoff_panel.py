"""MuJoCo simulation and an application command line in one window."""

from collections import deque
import math
import time

from tuning_panel import tk, ttk, Image, ImageTk, FONT
import mujoco as mj

from handoff import replay, start


class HandoffWindow:
    def __init__(
        self, root, pads=False, offset_mm=0.0, *, build=None, experiment=replay, initial_mass=24.0
    ):
        self.build = build or (lambda mass, paths: start(mass, paths, pads, offset_mm))
        self.experiment = experiment
        self.pads = pads
        self.offset_mm = offset_mm
        self.root = root
        root.title("OpenArm · 左右手接力实验")
        self.paths = None
        self.renderer = None
        self.steps = None
        self.queue = deque()
        self.running = False
        self.camera = "grasp"
        self.mass = initial_mass
        self.status = tk.StringVar()
        self.view = ttk.Label(root)
        self.view.pack()
        ttk.Label(root, textvariable=self.status, font=(FONT, 11)).pack(anchor="w", padx=12)
        self.torques = tk.StringVar()
        ttk.Label(root, textvariable=self.torques, font=(FONT, 10)).pack(anchor="w", padx=12)
        entry_row = ttk.Frame(root, padding=(12, 6))
        entry_row.pack(fill="x")
        ttk.Label(entry_row, text="命令 > ").pack(side="left")
        self.entry = ttk.Entry(entry_row, font=("DejaVu Sans Mono", 12))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.submit)
        ttk.Button(entry_row, text="执行", command=self.submit).pack(side="left", padx=4)
        self.log = tk.Text(
            root,
            height=6,
            width=85,
            bg="#182a34",
            fg="#e2f2ee",
            wrap="word",
            font=(FONT, 10),
            state="disabled",
        )
        self.log.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.write(
            f"输入 run {initial_mass:g} 运行 {initial_mass:g} g 接力。输入 help 查看质量扫描和视角命令。"
        )
        self.prepare(self.mass)
        self.draw()
        self.entry.focus_set()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(30, self.tick)

    def write(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def prepare(self, mass):
        model, data, paths = self.build(mass, self.paths)
        if self.renderer:
            self.renderer.close()
        self.model, self.data, self.paths = model, data, paths
        self.mass = mass
        self.renderer = mj.Renderer(model, height=400, width=720)
        self.steps = self.experiment(model, data, paths)
        self.running = False
        self.status.set(f"待运行　工件 {mass:g} g　｜　球腕 X/Y 3.13 N·m　Z 2.22 N·m")

    def draw(self):
        left, right = self.data.actuator_force.reshape(2, 8)[:, 4:7]
        forces = "　".join(
            f"{side} ({x:+.2f}, {y:+.2f}, {z:+.2f})"
            for side, (x, y, z) in zip(("左腕", "右腕"), (left, right))
        )
        self.torques.set(f"实际驱动力矩 XYZ / N·m　{forces}")
        self.renderer.update_scene(self.data, camera=self.camera)
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.view.configure(image=self.photo)

    @staticmethod
    def positive(token):
        value = float(token)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("请输入正的有限数值")
        return value

    def submit(self, event=None):
        line = self.entry.get().strip()
        self.entry.delete(0, "end")
        if not line:
            return
        self.write("> " + line)
        cmd, *args = line.lower().split()
        try:
            if cmd == "help" and not args:
                self.write(
                    "run [克]  从头运行　｜　mass 克  载入待运行　｜　sweep 起始克 终止克 步长克\n"
                    "pause 暂停　｜　resume 继续　｜　reset 复位　｜　camera grasp 或 camera overview 切换视角"
                )
            elif (
                (cmd == "run" and len(args) <= 1)
                or (cmd == "mass" and len(args) == 1)
                or (cmd == "reset" and not args)
            ):
                mass = self.positive(args[0]) if args else self.mass
                self.prepare(mass)
                self.queue.clear()
                self.running = cmd == "run"
                self.draw()
            elif cmd == "sweep" and len(args) == 3:
                lo, hi, delta = map(self.positive, args)
                if hi < lo or (hi - lo) / delta >= 500:
                    raise ValueError("终值需大于等于起值，每轮最多 500 个质量点")
                self.prepare(lo)
                self.queue = deque(
                    lo + i * delta for i in range(1, 1 + math.floor((hi - lo) / delta + 1e-10))
                )
                self.running = True
            elif cmd in ("pause", "resume") and not args:
                if self.steps is None:
                    raise ValueError("本轮已结束，请输入 run 重新开始")
                self.running = cmd == "resume"
                self.write("继续" if self.running else "已暂停")
            elif cmd == "camera" and args in (["grasp"], ["overview"]):
                self.camera = args[0]
                self.draw()
            else:
                raise ValueError("命令或参数有误，输入 help 查看用法")
        except (ValueError, OverflowError) as exc:
            self.write(str(exc))

    def tick(self):
        wall = time.monotonic()
        if self.running:
            for _ in range(round(0.04 / self.model.opt.timestep)):
                try:
                    phase, h, touch = next(self.steps)
                except StopIteration as end:
                    row = end.value
                    outcome = "通过" if row["passed"] else "失败"
                    self.write(
                        f'{self.mass:g} g　{outcome}　放置误差 {row["placement_error_mm"]} mm　'
                        + "、".join(row["failures"])
                    )
                    self.status.set(f"完成　{self.mass:g} g　{outcome}")
                    self.steps = None
                    self.running = False
                    if self.queue:
                        self.prepare(self.queue.popleft())
                        self.running = True
                    break
                self.status.set(
                    f"{self.mass:g} g　{phase}　{self.data.time:.2f} s　"
                    f"高度变化 {1000*h:.1f} mm　左指 {sum(touch[:2])}/2　右指 {sum(touch[2:])}/2"
                )
            self.draw()
        self.root.after(max(1, 40 - int(1000 * (time.monotonic() - wall))), self.tick)

    def close(self):
        if self.renderer:
            self.renderer.close()
        self.root.destroy()


def main(pads=False, offset_mm=0.0):
    root = tk.Tk()
    HandoffWindow(root, pads, offset_mm)
    root.mainloop()
