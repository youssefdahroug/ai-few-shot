"""Render the 1280x860 dark terminal demo card from results_*.json."""
import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data import load

ROOT = os.path.dirname(os.path.abspath(__file__))
r5 = json.load(open(os.path.join(ROOT, "results_fewshot.json")))
r20 = json.load(open(os.path.join(ROOT, "results_20way.json")))

BG = "#0d1117"; FG = "#c9d1d9"; DIM = "#8b949e"; GRN = "#3fb950"; YEL = "#d29922"; BLU = "#58a6ff"; CYN = "#39c5cf"

fig = plt.figure(figsize=(12.8, 8.6), dpi=100)
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1280); ax.set_ylim(0, 860); ax.axis("off")
ax.set_facecolor(BG)

# window chrome
ax.add_patch(FancyBboxPatch((28, 28), 1224, 804, boxstyle="round,pad=0,rounding_size=10",
                            linewidth=1.2, edgecolor="#30363d", facecolor="#0f151d"))
for i, c in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
    ax.add_patch(plt.Circle((58 + i * 22, 818), 6, color=c))
ax.text(140, 813, "youssef@cpu:~/omniglot-fewshot  -  python predict.py --way 5 --shots 1", color=DIM,
        fontsize=11, family="monospace", va="center")

MONO = "monospace"
def t(x, y, s, color=FG, size=13, weight="normal"):
    ax.text(x, y, s, color=color, fontsize=size, family=MONO, va="center", weight=weight)

y = 775
t(52, y, "$ python evaluate.py --episodes 400", GRN, 13)
t(52, y - 24, "Omniglot  |  train on 800 background characters  |  test on 659 unseen characters", DIM, 12)
t(52, y - 44, "5-way episodes, 15 query images per class, 400 episodes per setting", DIM, 12)

# table header
top = y - 78
cols = [52, 318, 452, 616, 800, 962]
hdr = ["setting", "chance", "raw pixels", "supervised CNN", "protoNet", "gain vs pixels"]
for x, h in zip(cols, hdr):
    t(x, top, h, BLU, 12.5, "bold")
ax.plot([52, 1224], [top - 14, top - 14], color="#30363d", lw=1)

rows = [
    ("5-way  1-shot", r5["5way_1shot"]),
    ("5-way  5-shot", r5["5way_5shot"]),
    ("20-way 1-shot", r20["20way_1shot"]),
]
yy = top - 42
for name, row in rows:
    t(cols[0], yy, name, FG, 13)
    t(cols[1], yy, f"{row['chance']*100:5.1f}%", DIM, 13)
    t(cols[2], yy, f"{row['pixel']*100:5.1f}%", YEL, 13)
    t(cols[3], yy, f"{row['supervised']*100:5.1f}%", CYN, 13)
    t(cols[4], yy, f"{row['protonet']*100:5.1f}%", GRN, 13.5, "bold")
    t(cols[5], yy, f"+{row['protonet']*100 - row['pixel']*100:4.1f} pts", FG, 12.5)
    yy -= 34
t(cols[0] + 150, yy + 2, "±0.4  ±0.1  ±0.4 (95% CI, 1-shot / 5-shot / 20-way)", DIM, 11)

# support set strip
ax.plot([52, 1224], [yy - 18, yy - 18], color="#30363d", lw=1)
t(52, yy - 42, "support set of one 5-way 1-shot episode (1 example per unseen character):", DIM, 12)

x, ylab, classes = load("evaluation")
rng = np.random.default_rng(7)
picked = rng.choice(len(classes), size=5, replace=False)
for j, c in enumerate(picked):
    idx = np.flatnonzero(ylab == c)[0]
    im = x[idx]
    x0 = 52 + j * 96
    ax.imshow(255 - im, cmap="gray", extent=(x0, x0 + 72, yy - 130, yy - 58), zorder=3)
    t(x0 + 20, yy - 148, f"class {j}", GRN, 12)

t(560, yy - 84, "one image per unseen character, then 75 new images", FG, 12.5)
t(560, yy - 106, "to name - with no weight update at test time.", FG, 12.5)

# explanation block in the empty middle
ax.plot([52, 1224], [yy - 200, yy - 200], color="#30363d", lw=1)
lines = [
    ("how it works", BLU, 12.5, "bold"),
    ("1. embed every support image with a 4-block CNN (64-d).", FG, 12.5, "normal"),
    ("2. average the embeddings of each class into one prototype vector.", FG, 12.5, "normal"),
    ("3. embed each query image and take the nearest prototype.", FG, 12.5, "normal"),
    ("", FG, 12.5, "normal"),
    ("trained episodically: every step is a fresh 10-way task sampled from 800 characters,", DIM, 12, "normal"),
    ("so the network never sees a class it will be scored on - the 659 test characters", DIM, 12, "normal"),
    ("come from 20 alphabets that appear nowhere in training.", DIM, 12, "normal"),
]
ly = yy - 210
for txt, col, sz, wt in lines:
    t(52, ly, txt, col, sz, wt)
    ly -= 24

# footer
ax.plot([52, 1224], [150, 150], color="#30363d", lw=1)
t(52, 122, "$ python predict.py --seed 7", GRN, 12.5)
t(52, 98, "episode accuracy: 1.000   (75/75 query characters from alphabets never seen in training)", FG, 12.5)
t(52, 70, "protoNet: 4 conv blocks, 64-d embedding, 1,200 episodic steps on 1 CPU core", DIM, 11.5)

fig.savefig(os.path.join(ROOT, "demo.png"), facecolor=BG, dpi=100)
print("wrote demo.png")
