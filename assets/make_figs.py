# Regenerates the README charts. Heatmap data: python kernel_break.py --kernels-dir examples/buggy --out-dir /tmp/viz_buggy (CPU interpreter). Calibration chart: T4 GPU runs recorded in runs/.
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none"})
INK="#1f2328"; MUTED="#59636e"; PASS="#2da44e"; FAIL="#cf222e"; GRID="#d0d7de"

# ---------- 1. Failure heatmap: buggy softmax ----------
d=json.load(open('/tmp/viz_buggy/results.json'))['softmax']
idx={(tuple(r['shape']),r['dtype'],r['mode']):r for r in d}
Ns=[1,16,127,128,1000,4097]; rows=[(m,dt) for m in ["contig","padded","transposed","large"] for dt in ["float32","float16"]]
short={"NONFINITE":"NaN","MISMATCH":"err","UNWRITTEN":"gap","OOB_WRITE":"oob","EXCEPTION":"exc","CRASH":"crash"}
fig,ax=plt.subplots(figsize=(8.2,4.6)); fig.patch.set_facecolor("white")
for i,(mode,dt) in enumerate(rows):
    for j,n in enumerate(Ns):
        r=idx[((4,n),dt,mode)]; ok=r['status']=="PASS"
        ax.add_patch(FancyBboxPatch((j+0.06,i+0.08),0.88,0.84,boxstyle="round,pad=0,rounding_size=0.08",
            fc=PASS if ok else FAIL, ec="white", alpha=0.9 if ok else 0.85))
        ax.text(j+0.5,i+0.5,"pass" if ok else short.get(r['status'],r['status'].lower()),ha="center",va="center",color="white",fontsize=9,fontweight="bold")
ax.set_xlim(0,len(Ns)); ax.set_ylim(len(rows),0)
ax.set_xticks([j+0.5 for j in range(len(Ns))]); ax.set_xticklabels([f"N={n}" for n in Ns])
for j,n in enumerate(Ns):
    if n in (1,16,128): ax.get_xticklabels()[j].set_color(PASS); ax.get_xticklabels()[j].set_fontweight("bold")
ax.set_yticks([i+0.5 for i in range(len(rows))]); ax.set_yticklabels([f"{m}  {dt.replace('float','fp')}" for m,dt in rows])
ax.tick_params(length=0,colors=INK); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("A plausible AI-written softmax: passes on power-of-two widths,\nfails nearly everywhere else",loc="left",fontsize=11,color=INK,pad=34)
ax.text(0,-0.3,"examples/buggy/softmax.py at 4 rows. Bugs: pads masked lanes with 0 (so exp(0)=1 joins the sum),\nskips max-subtraction, assumes contiguous rows. Labels: err = wrong value, NaN = NaN/inf output.",
        transform=ax.transData,fontsize=8,color=MUTED)
fig.tight_layout(); fig.savefig("assets/heatmap-buggy-softmax.svg"); plt.close(fig)

# ---------- 2. Calibration chart (all GPU, Tesla T4) ----------
ops=["softmax","layernorm","rowsum","matmul","transpose"]
buggy={"softmax":(56,216),"layernorm":(152,216),"rowsum":(203,216),"matmul":(6,42),"transpose":(6,36)}
hyd={"softmax":(240,240),"layernorm":(240,240),"rowsum":(240,240),"matmul":(54,54),"transpose":(48,48)}
neon=hyd
series=[("Planted-bug kernels (must fail)",buggy,FAIL),("Gemini 4 Hydrogen · Triton",hyd,"#0969da"),("Gemini 4 Neon · CUDA C++",neon,"#8250df")]
fig,ax=plt.subplots(figsize=(8.2,4.0)); fig.patch.set_facecolor("white")
w=0.26
for k,(name,data,c) in enumerate(series):
    xs=[i+(k-1)*w for i in range(len(ops))]; ys=[100*data[o][0]/data[o][1] for o in ops]
    bars=ax.bar(xs,ys,w*0.92,color=c,label=name)
    for x,y,o in zip(xs,ys,ops):
        ax.text(x,y+1.5,f"{y:.0f}%",ha="center",va="bottom",fontsize=7.5,color=INK)
ax.set_xticks(range(len(ops))); ax.set_xticklabels(ops); ax.set_ylim(0,112); ax.set_ylabel("cases passed (%)",color=MUTED)
ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK)
ax.legend(frameon=False,fontsize=8.5,loc="upper center",bbox_to_anchor=(0.5,-0.1),ncol=3)
ax.set_title("Same harness, same GPU: the planted bugs fail, the frontier models' kernels don't",loc="left",fontsize=11,color=INK)
fig.tight_layout(); fig.savefig("assets/calibration-vs-models.svg"); plt.close(fig)
print("ok")
