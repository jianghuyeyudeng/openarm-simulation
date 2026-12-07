"""Render experimental maps from verified MuJoCo configurations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import HERE, GRID, np, json

plt.rcParams.update({"font.family":"Noto Sans CJK JP", "axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False})
w = np.load(HERE/"witnesses.npz")
records = json.loads((HERE/"singularities.json").read_text())
keys = [set(map(tuple,w[s+"_key"])) for s in ("left","right")]
groups = [np.array(sorted(x))*GRID for x in (keys[0]-keys[1], keys[1]-keys[0], keys[1]&keys[0])]
colors = ["#007E87", "#C56524", "#7356A6"]
fig = plt.figure(figsize=(13,9),layout="constrained")
fig.suptitle("改装 OpenArm 双臂  |  三维可达性与奇异构型", fontsize=20)
def axes3(n):
    ax = fig.add_subplot(2,2,n, projection="3d", proj_type="ortho")
    ax.view_init(22, 32)
    ax.set(xlim=(-.65,.65),ylim=(-.8,.8),zlim=(0,1.35),xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)")
    ax.set_box_aspect((1.3,1.6,1.35))
    return ax

ax=axes3(1)
for ps,c,name in zip(groups,colors,["仅左手","仅右手","两手分别可达"]):
    ax.scatter(*ps[::4].T, c=c,s=4,alpha=.48,depthshade=False, label=name)
ax.set_title("A   左右夹爪的三维位置（抽样显示）",loc="left")
ax.legend(loc="upper left",fontsize=8,markerscale=3)
ax=fig.add_subplot(222)
for ps,c,name in zip(groups,colors,["仅左手","仅右手","两手分别可达"]):
    p=ps[np.isclose(ps[:,2],.65)]
    ax.scatter(p[:,0],p[:,1],s=32,marker="s",color=c,label=name)
ax.set(xlabel="X (m)", ylabel="Y (m)",aspect="equal")
ax.set_title("B   水平剖面  Z = 0.65 m（全部通过点）",loc="left")
ax=axes3(3)
p=w["pair_key"]*GRID
ax.scatter(*p[::3].T,s=4,color="#668798",alpha=.34,depthshade=False,label="可达中点")
path=np.load(HERE/"trajectory.npz")["center"]
for offset,c,label in [(0, "#222222","中点轨迹"),(.10,colors[0],"左手轨迹"),(-.10,colors[1],"右手轨迹")]:
    ax.plot(path[:,0],path[:,1]+offset,path[:,2],color=c,lw=2,label=label)
ax.set_title("C   双手同时到位（横向间距 0.20 m）",loc="left")
ax.legend(loc="upper left",fontsize=8)
ax=fig.add_subplot(224)
for task,marker,c,name,rows in [("position","o",colors[0],"位置秩 2/3",3),("pose","x","#A73243","位姿秩 5/6",6)]:
    pts=np.array([rec["xyz_m"] for rec in records if rec["task"]==task and rec["rank"]<rows])
    ax.scatter(pts[:,1],pts[:,2],s=70,marker=marker,color=c,label=name)
ax.axvline(0,color=".7",lw=.7)
ax.set(xlabel="Y (m)",ylabel="Z (m)",ylim=(0,1.35),aspect="equal")
ax.set_title("D   奇异构型的夹爪位置（沿 X 轴投影）",loc="left")
ax.legend(loc="lower center",fontsize=9,ncol=2)
fig.savefig(HERE/"workspace.png",dpi=155)
