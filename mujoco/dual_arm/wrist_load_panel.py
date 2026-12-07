"""Interactive window for the physical wrist load bench."""

from collections import deque
import math
import time

import mujoco as mj
from tuning_panel import tk, ttk, Image, ImageTk, FONT
from wrist_load import AXES, run_trial


class BenchWindow:
    def __init__(self, root):
        self.root = root
        root.title("OpenArm · 球腕负载试验台")
        self.image = ttk.Label(root)
        self.image.pack()
        self.status = tk.StringVar()
        self.forces = tk.StringVar()
        for field in (self.status, self.forces):
            ttk.Label(root, textvariable=field, font=(FONT, 11)).pack(anchor="w", padx=12)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="命令 > ").pack(side="left")
        self.entry = ttk.Entry(bar, font=("DejaVu Sans Mono", 12))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.submit)
        ttk.Button(bar, text="执行", command=self.submit).pack(side="left", padx=6)
        self.log = tk.Text(
            root,
            height=6,
            width=84,
            wrap="word",
            bg="#182a34",
            fg="#e2f2ee",
            font=(FONT, 10),
            state="disabled",
        )
        self.log.pack(fill="x", padx=8, pady=(0, 8))
        self.renderer = None
        self.queue = deque()
        self.running = False
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.set_view("wide")
        self.write("输入 run x 1300 测试 X 轴 1300 g。输入 sweep z 900 930 5 观察 Z 轴饱和。")
        self.load("x", 38)
        self.draw()
        self.entry.focus_set()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(40, self.tick)

    def set_view(self, view):
        close = view == "close"
        self.camera.lookat[:] = [0.209, -0.006, 0.496] if close else [0.08, -0.065, 0.445]
        self.camera.distance = 0.19 if close else 0.65
        self.camera.azimuth = 134
        self.camera.elevation = -21

    def write(self, s):
        self.log.configure(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def load(self, axis, mass):
        if axis not in tuple(AXES) or not math.isfinite(mass) or mass <= 0:
            raise ValueError("请输入轴 x/y/z 和正的质量，单位为 g")
        trial = run_trial(axis, mass)
        frame = next(trial)
        if self.renderer:
            self.renderer.close()
        self.axis, self.mass, self.trial = axis, mass, trial
        self.model, self.data, self.stage, self.slip, self.error = frame
        self.renderer = mj.Renderer(self.model, height=400, width=720)

    def draw(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.image.configure(image=self.photo)
        self.status.set(
            f"{self.axis.upper()} 轴　{self.mass:g} g　{self.stage}　{self.data.time:.2f} s"
            f"　工件相对位移 {self.slip:.3f} mm　腕角误差 {self.error:.2f}°"
        )
        values = "　".join(
            f"{a.upper()} {v:+.3f} / ±{cap:.2f}"
            for a, v, cap in zip(
                AXES, self.data.actuator_force[:3], self.model.actuator_forcerange[:3, 1]
            )
        )
        self.forces.set("实际 / 额定力矩（N·m）　" + values)

    def submit(self, event=None):
        line = self.entry.get().strip().lower()
        self.entry.delete(0, "end")
        if not line:
            return
        self.write("> " + line)
        cmd, *args = line.split()
        try:
            if cmd == "run" and len(args) == 2:
                self.load(args[0], float(args[1]))
                self.queue.clear()
                self.running = True
            elif cmd == "sweep" and len(args) == 4:
                axis = args[0]
                low, high, step = map(float, args[1:])
                if not all(math.isfinite(v) and v > 0 for v in (low, high, step)) or high < low:
                    raise ValueError("请输入递增的质量区间和正步长")
                count = math.floor((high - low) / step + 1e-10)
                if count >= 1000:
                    raise ValueError("每轮最多 1000 个工况")
                self.load(axis, low)
                self.queue = deque((axis, low + step * i) for i in range(1, count + 1))
                self.running = True
            elif cmd == "view" and args in (["close"], ["wide"]):
                self.set_view(args[0])
            elif cmd == "reset" and not args:
                self.load(self.axis, self.mass)
                self.queue.clear()
                self.running = False
            elif cmd in ("pause", "resume") and not args and self.trial is not None:
                self.running = cmd == "resume"
            elif cmd == "help":
                self.write(
                    "run 轴 克　｜　sweep 轴 起始克 终止克 步长克　｜　pause / resume / reset　｜　view close / view wide"
                )
            else:
                raise ValueError("命令或参数有误，输入 help 查看用法")
            self.draw()
        except (ValueError, OverflowError) as exc:
            self.write(str(exc))

    def tick(self):
        start = time.monotonic()
        if self.running:
            for _ in range(round(0.04 / self.model.opt.timestep)):
                try:
                    _, _, self.stage, self.slip, self.error = next(self.trial)
                except StopIteration as end:
                    r = end.value
                    outcome = "通过" if r["passed"] else "超出试验条件"
                    self.stage = outcome
                    self.write(
                        f'{self.axis.upper()} {self.mass:g} g　{outcome}　夹持稳定 {r["stable_grasp"]}　'
                        f'目标姿态所需力矩 {r["target_Nm"]} N·m　悬持最大腕角误差 {r["hold_error_deg"]}°'
                    )
                    self.running = False
                    self.trial = None
                    if self.queue:
                        self.load(*self.queue.popleft())
                        self.running = True
                    break
            self.draw()
        self.root.after(max(1, 40 - round((time.monotonic() - start) * 1000)), self.tick)

    def close(self):
        if self.renderer:
            self.renderer.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    BenchWindow(root)
    root.mainloop()
