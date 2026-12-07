"""Plot true grid sections, with coordinates expressed in the stand's world frame."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
cn=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if cn.exists():
    font_manager.fontManager.addfont(str(cn))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(cn)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#293c46",
                     "xtick.color":"#40535d","ytick.color":"#40535d","axes.edgecolor":"#b9c8c9",
                     "legend.frameon":False,"axes.titlesize":14,"font.size":10})
w=np.load(root/"witnesses_25mm.npz")
h=float(w["pitch_m"])
trials=json.loads((root/"load_trials.json").read_text())
fig,axes=plt.subplots(2,2,figsize=(11.3,9.4))
fig.subplots_adjust(left=.09,right=.966,bottom=.075,top=.855,wspace=.34,hspace=.66)
fig.text(.065,.955,"改装 OpenArm 双臂工作空间",fontsize=23,color="#172d38",weight="bold")
fig.text(.067,.913,"MuJoCo 位置与姿态验证   /   网格间距 25 mm   /   坐标原点为支架底面中心",fontsize=12,color="#425a65")
white="#f5f7f6";green="#57a99f";blue="#73a3ce";dark="#2e5c71";orange="#efac60"
def grid(ax,keys,plane,fixed,colors,lims):
    ax.set_facecolor(white)
    i,j=plane
    k=3-i-j
    x=np.arange(round(lims[0][0]/h),round(lims[0][1]/h)+1)
    y=np.arange(round(lims[1][0]/h),round(lims[1][1]/h)+1)
    z=np.zeros((len(y),len(x)),int)
    for t,key in enumerate(keys):
        a=w[key+"_indices"];s=a[a[:,k]==round(fixed/h)]
        s=s[(s[:,i]>=x[0])&(s[:,i]<=x[-1])&(s[:,j]>=y[0])&(s[:,j]<=y[-1])]
        z[s[:,j]-y[0],s[:,i]-x[0]]+=2**t
    ax.imshow(z,origin="lower",interpolation="nearest",extent=[(x[0]-.5)*h,(x[-1]+.5)*h,(y[0]-.5)*h,(y[-1]+.5)*h],
              cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(len(colors)+1)-.5,len(colors)),aspect="equal")
    ax.set_xlabel("XYZ"[i]+"（m）");ax.set_ylabel("XYZ"[j]+"（m）")
    ax.tick_params(length=3)
def title(ax,text):
    ax.set_title(text,loc="left",pad=10,color="#193745",weight="bold")
def legend(ax,colors,names):
    ax.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)],loc="upper center",
              bbox_to_anchor=(.5,-.18),ncol=len(colors),handlelength=.9,columnspacing=1.35,fontsize=9)
a,b,c,d=axes.ravel()
grid(a,["mobile","right_mobile"],(0,1),.40,[white,green,blue,dark],[(-.62,.65),(-.75,.75)])
title(a,"单臂位置可达区   ·   Z = 0.40 m")
legend(a,[green,blue,dark],["仅左手","仅右手","两手各自可达"])
grid(b,["mobile","locked"],(0,2),0,[white,orange,white,dark],[(-.60,.63),(.08,1.30)])
title(b,"球腕带来的新增区域   ·   左臂 Y = 0")
legend(b,[dark,orange],["腕锁零也可达","启用球腕后新增"])
for ax,plane,fixed,lims,subtitle in [(c,(0,2),0,[(.075,.575),(.25,.90)],"工件中心   ·   Y = 0"),
                                      (d,(1,2),.325,[(-.175,.175),(.25,.85)],"工件中心   ·   X = 0.325 m")]:
    grid(ax,["cooperative"],plane,fixed,[white,"#8dbdb1"],lims);title(ax,subtitle)
    i,j=plane;k=3-i-j
    for t in trials:
        p=t["center_m"]
        if abs(p[k]-fixed)>1e-7:continue
        ax.scatter(p[i],p[j],marker="o" if t["passed"] else "X",s=63,
                   c="#184c62" if t["passed"] else "#b94231",edgecolors="white",linewidth=.8,zorder=4)
    handles=[Patch(color="#8dbdb1",label="协作可达"),Line2D([],[],marker="o",color="#184c62",ls="",label="抓放通过"),
             Line2D([],[],marker="X",color="#b94231",ls="",label="轨迹未通过")]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,fontsize=9,columnspacing=1,handlelength=.9)
fig.savefig(root/"workspace_sections.png",dpi=175,bbox_inches="tight",pad_inches=.33)
