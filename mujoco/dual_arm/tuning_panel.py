"""Desktop tuning panel for the dual-arm MuJoCo simulation."""
import time
import ctypes
from pathlib import Path
import sys
import sysconfig

# Some Linux Conda builds ship Tk without Xft. The system Tk 8.6 supports
# antialiased CJK fonts; prefer the matching distro Tcl/Tk pair when present.
if sys.platform.startswith("linux") and (Path(sys.prefix) / "conda-meta").is_dir():
    libdir = Path("/usr/lib") / (sysconfig.get_config_var("MULTIARCH") or "")
    distro_tk = [libdir / name for name in ("libtcl8.6.so", "libtk8.6.so")]
    if all(lib.exists() for lib in distro_tk) and (Path(sys.prefix) / "lib/libtk8.6.so").exists():
        try:
            for lib in distro_tk:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass  # Use the Python environment's native Tk when the OS libraries cannot load.

import tkinter as tk
from tkinter import ttk

import mujoco as mj
import numpy as np
from PIL import Image, ImageTk

from carry import ContactMonitor, PHASES, Settings, drive, load_model, plan, ready, trial

BG, PAPER, TEXT, MUTED = "#eaf0ef", "#ffffff", "#19353a", "#526b70"
TEAL, LIGHT, BORDER = "#12675f", "#e1eeeb", "#cedbd9"
FONT = "Noto Sans CJK SC"
PARAMS = (
    ("mass_g", "工件质量", "g", 50, 700, 10),
    ("torque_nm", "单爪力矩上限", "N·m", .10, 1.50, .05),
    ("friction", "指尖滑动摩擦系数", "", .10, 1.5, .05),
    ("lift_mm", "指令抬升高度", "mm", 35, 90, 1),
    ("transfer_mm", "水平搬运距离", "mm", 30, 100, 1),
    ("hold_s", "悬停时间", "s", .5, 3., .1),
)
PHASE_ZH = dict(zip([p[0] for p in PHASES],
                    ["接近工件", "闭合夹爪", "上抬", "悬停", "水平搬运", "下放", "松开夹爪", "撤离"]))
JOINT_LABELS = ("J1", "J2", "J3", "J4", "腕 X", "腕 Y", "腕 Z", "夹爪")
# Rounded detail for display only. The slider endpoints come directly from the compiled joint limits.


def label(parent, text="", var=None, size=10, bold=False, color=TEXT, bg=PAPER, **kw):
    return tk.Label(parent, text=text, textvariable=var, font=(FONT,size,"bold" if bold else "normal"),
                    fg=color,bg=bg,bd=0,anchor="w",**kw)


def button(parent, caption, command, primary=False):
    return tk.Button(parent, text=caption, command=command, font=(FONT,10,"bold" if primary else "normal"),
                     bg=TEAL if primary else LIGHT, fg="white" if primary else TEXT,
                     activebackground="#217c70" if primary else BORDER,
                     activeforeground="white" if primary else TEXT, disabledforeground="#89a09f",
                     relief="flat",bd=0,highlightthickness=0,padx=11,pady=6,cursor="hand2")


def slider(parent, lo, hi, step, var, callback):
    return tk.Scale(parent,from_=lo,to=hi,resolution=step,variable=var,command=callback,orient="horizontal",
                    showvalue=False,bd=1,bg="#a3c1bb",highlightthickness=0,activebackground=TEAL,
                    troughcolor=LIGHT,sliderrelief="raised",sliderlength=17,width=8,cursor="hand2")


class Panel:
    def __init__(self, root):
        self.root = root
        root.title("OpenArm · 双臂仿真调参")
        width = min(1280,root.winfo_screenwidth()-32)
        height = min(810,root.winfo_screenheight()-70)
        root.geometry(f"{width}x{height}")
        root.minsize(min(width,930),min(height,660));root.configure(bg=BG)
        self.settings = Settings()
        self.model = load_model(self.settings)
        self.paths = plan(self.model,self.settings.lift_mm)
        self.data = ready(self.model,self.paths)
        self.monitor = ContactMonitor(self.model)
        self.renderer = None
        self.photo = None
        self.camera = mj.MjvCamera()
        self.manual = False
        self.status = "就绪"
        self.stream = None
        self.result = None
        self.touch = np.zeros(4,dtype=bool)
        self.height = 0.
        self.phase = "准备姿态"
        self.initial_z = self.data.body("load").xpos[2]
        self.last = time.monotonic()
        self.lag = 0.
        self.dirty = True
        self.closed = False
        self.pending_job = None
        self.last_drag = None
        self.active_side = 0
        self.message = tk.StringVar(value="调整右侧参数，点击“应用并运行”。")
        self.state_text = tk.StringVar()
        self.phase_text = tk.StringVar()
        self.telemetry = [tk.StringVar() for _ in range(4)]
        self.params = {}
        self.joint_vars = []
        self.joint_readouts = []
        self.manual_target = self.data.qpos[:18].reshape(2,9)[:,:8].copy()
        self.manual_cmd = self.manual_target.copy()
        self.build()
        self.set_camera(False)
        self.refresh()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.pending_job = root.after(10,self.tick)

    def build(self):
        head=tk.Frame(self.root,bg="#173c40",padx=20,pady=12);head.pack(fill="x")
        label(head,"OpenArm",size=18,bold=True,color="white",bg="#173c40").pack(side="left")
        label(head,"双臂协作搬运",size=14,color="#daede9",bg="#173c40").pack(side="left",padx=14)
        label(head,var=self.state_text,size=11,bold=True,color="#b7eee0",bg="#173c40").pack(side="right")
        shell=tk.Frame(self.root,bg=BG);shell.pack(fill="both",expand=True,padx=12,pady=12)
        side=tk.Frame(shell,bg=PAPER,width=318);side.pack(side="right",fill="y");side.pack_propagate(False)
        main=tk.Frame(shell,bg=PAPER);main.pack(side="left",fill="both",expand=True,padx=(0,12))
        toolbar=tk.Frame(main,bg=PAPER,padx=10,pady=7);toolbar.pack(fill="x")
        label(toolbar,"仿真视图",size=12,bold=True).pack(side="left")
        button(toolbar,"夹爪近景",lambda:self.set_camera(True)).pack(side="right")
        button(toolbar,"全景",lambda:self.set_camera(False)).pack(side="right",padx=4)
        self.canvas=tk.Canvas(main,bg="#b9c7c9",bd=0,highlightthickness=0,width=450,height=330)
        self.canvas.pack(fill="both",expand=True)
        self.image_item=self.canvas.create_image(0,0,anchor="nw")
        self.canvas.bind("<Configure>",lambda e:self.redraw())
        self.canvas.bind("<ButtonPress-1>",lambda e:setattr(self,"last_drag",(e.x,e.y)))
        self.canvas.bind("<B1-Motion>",self.orbit)
        self.canvas.bind("<Button-4>",lambda e:self.zoom(.9))
        self.canvas.bind("<Button-5>",lambda e:self.zoom(1.11))
        self.canvas.bind("<MouseWheel>",lambda e:self.zoom(.9 if e.delta>0 else 1.11))
        meter=tk.Frame(main,bg=PAPER,padx=12,pady=8);meter.pack(fill="x")
        for i,name in enumerate(("仿真时间","工件抬升","左爪接触","右爪接触")):
            box=tk.Frame(meter,bg=PAPER);box.grid(row=0,column=i,sticky="w")
            meter.columnconfigure(i,weight=1)
            label(box,name,color=MUTED,size=9).pack(anchor="w")
            label(box,var=self.telemetry[i],size=14,bold=True).pack(anchor="w")
        line=tk.Frame(main,bg=LIGHT,padx=12,pady=7);line.pack(fill="x")
        label(line,var=self.phase_text,color=TEAL,bold=True,bg=LIGHT).pack(side="left")
        label(line,"拖动旋转 · 滚轮缩放",color=MUTED,bg=LIGHT,size=9).pack(side="right")
        self.feedback=label(main,var=self.message,color=MUTED,justify="left",wraplength=600,padx=12,pady=8)
        self.feedback.pack(fill="x")

        style=ttk.Style(self.root);style.theme_use("clam")
        style.configure("TNotebook",background=PAPER,borderwidth=0)
        style.configure("TNotebook.Tab",font=(FONT,10,"bold"),padding=(12,8))
        style.map("TNotebook.Tab",foreground=[("selected",TEAL)],background=[("selected",LIGHT)])
        self.tabs=ttk.Notebook(side);self.tabs.pack(fill="both",expand=True,padx=10,pady=10)
        self.task_tab=tk.Frame(self.tabs,bg=PAPER);self.manual_tab=tk.Frame(self.tabs,bg=PAPER)
        self.tabs.add(self.task_tab,text="自动搬运");self.tabs.add(self.manual_tab,text="手动关节")
        # Keep actions visible and allow the parameter list to scroll on small screens.
        actions=tk.Frame(self.task_tab,bg=PAPER);actions.pack(side="bottom",fill="x",pady=6)
        self.start_btn=button(actions,"应用并运行",self.start,True);self.start_btn.pack(fill="x",pady=4)
        row=tk.Frame(actions,bg=PAPER);row.pack(fill="x")
        self.pause_btn=button(row,"暂停",self.pause);self.pause_btn.pack(side="left",fill="x",expand=True)
        button(row,"复位",self.reset).pack(side="right",fill="x",expand=True,padx=(5,0))
        content=self.scrollable(self.task_tab)
        header=tk.Frame(content,bg=PAPER);header.pack(fill="x",pady=(8,7))
        label(header,"任务参数",bold=True,size=12).pack(side="left")
        button(header,"默认值",self.defaults).pack(side="right")
        for key,name,unit,lo,hi,step in PARAMS:
            var=tk.DoubleVar(value=getattr(self.settings,key))
            self.params[key]=var
            row=tk.Frame(content,bg=PAPER);row.pack(fill="x",pady=(5,0))
            label(row,name).pack(side="left")
            value=tk.StringVar()
            def update(*_,v=var,t=value,suffix=unit):
                t.set(f"{v.get():g} {suffix}".strip())
                if hasattr(self,"pending"):self.update_pending()
            var.trace_add("write",update);update()
            label(row,var=value,bold=True,color=TEAL).pack(side="right")
            slider(content,lo,hi,step,var,None).pack(fill="x",pady=(1,4))
        self.pending=tk.StringVar(value="当前参数已应用")
        label(content,var=self.pending,size=9,color=MUTED).pack(anchor="w",pady=(2,6))
        self.manual_ui()
        self.tabs.bind("<<NotebookTabChanged>>",self.change_mode)

    def scrollable(self,parent):
        wrap=tk.Frame(parent,bg=PAPER);wrap.pack(fill="both",expand=True)
        canvas=tk.Canvas(wrap,bg=PAPER,bd=0,highlightthickness=0,width=240,height=260)
        bar=ttk.Scrollbar(wrap,orient="vertical",command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right",fill="y");canvas.pack(side="left",fill="both",expand=True)
        inner=tk.Frame(canvas,bg=PAPER,padx=4)
        item=canvas.create_window(0,0,anchor="nw",window=inner)
        inner.bind("<Configure>",lambda _:canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",lambda e:canvas.itemconfigure(item,width=e.width))
        return inner

    def manual_ui(self):
        content=self.scrollable(self.manual_tab)
        row=tk.Frame(content,bg=PAPER);row.pack(fill="x",pady=(10,4))
        self.side_name=tk.StringVar(value="左臂")
        self.selector=ttk.Combobox(row,values=["左臂","右臂"],state="readonly",width=6,
                                   textvariable=self.side_name,font=(FONT,10))
        self.selector.pack(side="left");self.selector.bind("<<ComboboxSelected>>",self.select_side)
        self.linked=tk.BooleanVar(value=True)
        tk.Checkbutton(row,text="镜像联动",variable=self.linked,command=self.link_arms,bg=PAPER,
                       font=(FONT,10),activebackground=PAPER).pack(side="right")
        label(content,"角度（°） · 目标 / 实际",size=9,color=MUTED).pack(anchor="w",pady=(1,3))
        for j,name in enumerate(JOINT_LABELS):
            var=tk.DoubleVar();actual=tk.StringVar()
            self.joint_vars.append(var);self.joint_readouts.append(actual)
            row=tk.Frame(content,bg=PAPER);row.pack(fill="x",pady=(3,0))
            label(row,name).pack(side="left");label(row,var=actual,color=TEAL).pack(side="right")
            lo,hi=np.rad2deg(self.model.jnt_range[j])
            slider(content,round(lo,2),round(hi,2),.1,var,None).pack(fill="x",pady=(0,3))
            var.trace_add("write",lambda *_,index=j:self.set_joint(index))
        self.sync_sliders()

    def sync_sliders(self):
        self.syncing=True
        try:
            for var,v in zip(self.joint_vars,np.rad2deg(self.manual_target[self.active_side])):
                var.set(round(v,1))
        finally:self.syncing=False

    def set_joint(self,j):
        if getattr(self,"syncing",False) or not self.manual:return
        angle=np.clip(np.deg2rad(self.joint_vars[j].get()),*self.model.jnt_range[j])
        self.manual_target[self.active_side,j]=angle
        if self.linked.get():self.manual_target[1-self.active_side,j]=angle

    def select_side(self,_=None):
        self.active_side=0 if self.side_name.get()=="左臂" else 1
        self.sync_sliders()

    def link_arms(self):
        if self.linked.get():self.manual_target[1-self.active_side]=self.manual_target[self.active_side]

    def change_mode(self,_=None):
        manual=self.tabs.select()==str(self.manual_tab)
        if manual==self.manual:return
        self.manual=manual
        if manual:
            self.stream=None;self.result=None
            self.manual_cmd=self.data.qpos[:18].reshape(2,9)[:,:8].copy()
            self.manual_target=self.manual_cmd.copy();self.link_arms();self.sync_sliders()
            self.status="手动";self.phase="关节控制"
            self.message.set("滑动设置目标角度；从动指随主动指开合。")
            self.clock_reset();self.refresh()
        else:self.reset()

    def defaults(self):
        for key,var in self.params.items():var.set(getattr(Settings(),key))

    def draft(self):
        return Settings(**{k:round(v.get(),5) for k,v in self.params.items()})

    def update_pending(self):
        self.pending.set("当前参数已应用" if self.draft()==self.settings else "有修改 · 点击“应用并运行”生效")

    def clock_reset(self):
        self.last=time.monotonic();self.lag=0.;self.dirty=True

    def clear_measurements(self):
        self.touch[:]=False;self.height=0.
        self.initial_z=self.data.body("load").xpos[2];self.result=None

    def reset(self):
        self.stream=None;self.data=ready(self.model,self.paths);self.clear_measurements()
        self.status="就绪";self.phase="准备姿态";self.message.set("已回到起点，可调整参数后运行。")
        self.clock_reset();self.refresh()

    def start(self):
        requested=self.draft()
        if requested!=self.settings:
            try:
                model=load_model(requested)
                paths=plan(model,requested.lift_mm)
            except ValueError:
                if self.status=="运行":self.pause()
                self.message.set("所选高度与距离没有可用轨迹，请减小高度或距离后重试。")
                return
            if self.renderer is not None:self.renderer.close();self.renderer=None
            self.model,self.paths,self.settings=model,paths,requested
            self.monitor=ContactMonitor(model)
        self.data=ready(self.model,self.paths);self.clear_measurements()
        self.stream=trial(self.model,self.data,self.paths,self.settings)
        self.status="运行";self.phase="接近工件";self.message.set(self.active_summary())
        self.clock_reset();self.update_pending();self.refresh()

    def active_summary(self):
        s=self.settings
        return f"本轮设定    {s.mass_g:g} g    ·    抬升 {s.lift_mm:g} mm    ·    搬运 {s.transfer_mm:g} mm    ·    悬停 {s.hold_s:g} s"

    def pause(self):
        if self.status=="运行":self.status="暂停"
        elif self.status=="暂停":self.status="运行"
        else:return
        self.clock_reset();self.refresh()

    def finish(self,result):
        self.stream=None;self.result=result;self.status="完成";self.phase="搬运通过" if result["task_passed"] else "搬运未通过"
        self.message.set(f'最高抬升 {result["peak_lift_mm"]:.1f} mm    ·    有效悬停 {result["hold_s"]:.2f} s'
                         f'    ·    落点误差 {result["placement_xy_error_mm"]:.2f} mm'
                         f'    ·    四指空中接触{"通过" if result["four_finger_contact_in_flight"] else "未通过"}')
        self.refresh()

    def manual_step(self):
        rate=np.deg2rad([35,35,35,40,45,45,75,35])*self.model.opt.timestep
        self.manual_cmd+=np.clip(self.manual_target-self.manual_cmd,-rate,rate)
        drive(self.model,self.data,self.manual_cmd[:,:7],self.manual_cmd[:,7])
        self.touch,_,_,_,_=self.monitor.read(self.model,self.data)
        self.height=self.data.body("load").xpos[2]-self.initial_z

    def tick(self):
        if self.closed:return
        now=time.monotonic()
        if self.status=="运行" or self.manual:
            self.lag+=min(now-self.last,.10)
            dt=self.model.opt.timestep
            steps=int(self.lag/dt);self.lag-=steps*dt
            for _ in range(steps):
                if self.manual:self.manual_step()
                else:
                    try:
                        phase,self.height,self.touch=next(self.stream)
                        self.phase=PHASE_ZH[phase]
                    except StopIteration as done:
                        self.finish(done.value);break
            self.dirty=True
        self.last=now
        if self.dirty:
            self.render();self.refresh();self.dirty=False
        self.pending_job=self.root.after(18,self.tick)

    def refresh(self):
        self.state_text.set(self.status);self.phase_text.set(self.phase)
        self.telemetry[0].set(f"{self.data.time:.2f} s")
        self.telemetry[1].set(f"{self.height*1000:.1f} mm")
        for i in (0,1):self.telemetry[i+2].set(f"{int(sum(self.touch[2*i:2*i+2]))} / 2")
        self.pause_btn.configure(text="继续" if self.status=="暂停" else "暂停",
                                 state="normal" if self.status in ("运行","暂停") else "disabled")
        if self.manual:
            actual=np.rad2deg(self.data.qpos[:18].reshape(2,9)[self.active_side,:8])
            for j,var in enumerate(self.joint_readouts):
                var.set(f"{np.rad2deg(self.manual_target[self.active_side,j]):.1f} / {actual[j]:.1f}")

    def set_camera(self,close):
        self.camera.type=mj.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:]=[.42,0,.43] if close else [.16,0,.39]
        self.camera.distance=1.00 if close else 1.70
        self.camera.azimuth=-168 if close else -154
        self.camera.elevation=-25 if close else -19
        self.redraw()

    def redraw(self):
        self.dirty=True

    def orbit(self,e):
        if self.last_drag:
            x,y=self.last_drag;self.camera.azimuth-=.30*(e.x-x)
            self.camera.elevation=np.clip(self.camera.elevation+.27*(e.y-y),-87,3)
        self.last_drag=(e.x,e.y);self.redraw()

    def zoom(self,scale):
        self.camera.distance=np.clip(self.camera.distance*scale,.3,3.8);self.redraw()

    def render(self):
        width,height=self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(width,height)<4:return
        scale=min(1.,800/width,480/height)
        w,h=max(2,int(width*scale)),max(2,int(height*scale))
        if self.renderer is None or (self.renderer.width,self.renderer.height)!=(w,h):
            if self.renderer is not None:self.renderer.close()
            self.renderer=mj.Renderer(self.model,width=w,height=h)
        self.renderer.update_scene(self.data,camera=self.camera)
        image=Image.fromarray(self.renderer.render())
        if image.size!=(width,height):image=image.resize((width,height),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(image,master=self.root)
        self.canvas.itemconfigure(self.image_item,image=self.photo)

    def close(self):
        self.closed=True
        if self.pending_job:self.root.after_cancel(self.pending_job)
        if self.renderer:self.renderer.close();self.renderer=None
        self.root.destroy()


def main():
    root=tk.Tk()
    try:
        Panel(root)
        root.mainloop()
    finally:
        if root.tk.call("info","commands","destroy"):
            try:root.destroy()
            except tk.TclError:pass


if __name__=="__main__":
    main()
