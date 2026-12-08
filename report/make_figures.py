"""
Render the report figures from the small CSV tables in results/ (no raw data needed).
Run from the repository root:  python report/make_figures.py
Output: report/figures/*.pdf
"""
import csv
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "savefig.bbox": "tight"})


def read(name):
    with open(os.path.join(RES, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- Figure 1: mass-send days
rows = read("mass_send_days.csv")
d = [date.fromisoformat(r["date"]) for r in rows]
s = [float(r["share_of_in_progress"]) for r in rows]
fig, ax = plt.subplots(figsize=(6.6, 2.3))
ax.vlines(d, 0, s, color="C0", lw=1.2)
ax.plot(d, s, "o", ms=3, color="C0")
i = d.index(date(2022, 2, 1))
ax.plot(d[i], s[i], "o", ms=6, color="C3")
ax.annotate("2022-02-01: 93%", (d[i], s[i]), xytext=(10, -4), textcoords="offset points", color="C3")
ax.set_ylim(0, 1); ax.set_ylabel("share of in-progress\njourneys promoted")
ax.set_title("Days on which at least 5% of in-progress journeys received a promotion "
             "(typical day: about 1%)")
ax.grid(alpha=0.3)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.savefig(os.path.join(FIG, "mass_send_days.pdf"))
plt.close(fig)


# ---------------------------------------------------------------- Figure 2: DAGs
def draw_dag(ax, nodes, edges, dashed_nodes, title):
    for k, (x, y, label) in nodes.items():
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="#dbe9f6" if k in ("A", "T", "Y") else "#f2f2f2",
                          ec="grey", ls="--" if k in dashed_nodes else "-"))
    for a, b in edges:
        xa, ya, _ = nodes[a]; xb, yb, _ = nodes[b]
        dashed = a in dashed_nodes
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, ls="--" if dashed else "-",
                                    color="grey" if dashed else "black", shrinkA=26, shrinkB=26))
    ax.set_title(title); ax.axis("off")


fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
draw_dag(a1, {
    "C": (0.0, 2.2, "Calendar time C\n(order month, weekday)"),
    "X": (0.0, -0.2, "Pre-order history X"),
    "A": (1.9, 1.0, "Promotion within\nL days (A)"),
    "M": (3.7, 2.2, "Post-order\nactivity M"),
    "Y": (5.2, 1.0, "Shipped within\n60 days (Y)"),
    "U": (3.7, -0.2, "Unmeasured U"),
}, [("C", "A"), ("C", "Y"), ("X", "A"), ("X", "Y"), ("A", "M"), ("M", "Y"), ("A", "Y"),
    ("U", "A"), ("U", "Y")], {"U", "M"}, "(a) Q1: adjust for {C, X}; do not adjust for M")
a1.set_xlim(-1.0, 6.2); a1.set_ylim(-0.8, 2.8)
draw_dag(a2, {
    "Z": (0.0, 1.0, "Mass-send\nday Z"),
    "T": (1.9, 1.0, "Promotion\non day D (T)"),
    "Y": (3.9, 1.0, "Order within\n7 days (Y)"),
    "X": (1.9, 2.3, "Behavior before D (X)"),
    "U": (2.9, -0.2, "Unmeasured U"),
    "W": (0.0, -0.2, "Calendar trend W"),
}, [("Z", "T"), ("T", "Y"), ("X", "T"), ("X", "Y"), ("U", "T"), ("U", "Y"), ("W", "Y")], {"U", "W"},
    "(b) Q2: Z is an instrument (no Z→Y, no U→Z)")
a2.set_xlim(-0.9, 4.8); a2.set_ylim(-0.8, 2.8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "dags.pdf"))
plt.close(fig)


# ---------------------------------------------------------------- Figure 3: overlap + forest
h = read("q1_ps_hist_L7.csv")
left = np.array([float(r["left"]) for r in h])
nt = np.array([int(r["n_treated"]) for r in h], float)
nc = np.array([int(r["n_control"]) for r in h], float)
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.35]})
b1.bar(left, nt / nt.sum() / 0.01, width=0.01, align="edge", alpha=0.55, label="treated (A=1)")
b1.bar(left, nc / nc.sum() / 0.01, width=0.01, align="edge", alpha=0.55, label="control (A=0)")
b1.set_xlim(0, 0.5); b1.set_xlabel("estimated propensity score"); b1.set_ylabel("density")
b1.set_title("(a) Overlap, L = 7"); b1.legend(fontsize=7)

est = [r for r in read("q1_estimates.csv") if r["outcome"] == "Y_ship"]
order = {"naive": 0, "gform": 1, "ipw": 2, "aipw": 3}
est.sort(key=lambda r: (int(r["landmark"]), order[r["method"]]))
items = [(f"L={r['landmark']:>2}  {r['method']}", float(r["ATE"]), float(r["CI_low"]), float(r["CI_high"]),
          r["method"] == "aipw") for r in est]
items += [(f"L= 7  AIPW, {r['analysis']}", float(r["ATE"]), float(r["CI_low"]), float(r["CI_high"]), False)
          for r in read("q1_sensitivity.csv")]
for k, (lab, m, lo, hi, main) in enumerate(items[::-1]):
    b2.plot([100 * lo, 100 * hi], [k, k], color="black", lw=0.9)
    b2.plot(100 * m, k, "o", ms=3.5, color="C3" if main else "C0")
b2.set_yticks(range(len(items))); b2.set_yticklabels([it[0] for it in items[::-1]], fontsize=6.5)
b2.axvline(0, color="grey", ls="--", lw=0.8)
b2.set_xlabel("ATE on P(ship in 60 d), pp, 95% CI")
b2.set_title("(b) Q1 estimates (red = AIPW)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "q1_overlap_forest.pdf"))
plt.close(fig)


# ---------------------------------------------------------------- Figure 4: Q2 natural experiment + Layer 3
bd = [r for r in read("blast_by_date.csv") if r["population"].startswith("Q2")]
bd.sort(key=lambda r: r["D"])
fig, (c1, c2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.15, 1]})
x = np.arange(len(bd))
c1.bar(x, [float(r["P(T)"]) for r in bd], width=0.55, alpha=0.45,
       color=["C3" if r["Z"] == "1" else "C0" for r in bd], label="P(promotion on D)")
c1.set_ylim(0, 1.05); c1.set_ylabel("share promoted on D")
c1.set_xticks(x); c1.set_xticklabels([r["D"][5:] for r in bd])
c1b = c1.twinx()
c1b.plot(x, [100 * float(r["P(Y)"]) for r in bd], "ko-", ms=3.5, label="P(order within 7 days)")
c1b.set_ylim(0, 3.2); c1b.set_ylabel("% ordering within 7 days")
c1.set_title("(a) Approved, not yet ordered (≈32k per date)")
hs = c1.get_legend_handles_labels(); hs2 = c1b.get_legend_handles_labels()
c1.legend(hs[0] + hs2[0], hs[1] + hs2[1], fontsize=7, loc="upper left")

l3 = read("q2_counterfactual.csv")
for j, (spec, col, off) in enumerate([("linear calendar trend", "C3", 0.12), ("Feb 1 vs Jan 4-25", "C0", -0.12)]):
    r = {q["quantity"]: q for q in l3 if q["spec"] == spec}
    for k, q in enumerate(["PN", "PS", "PNS"]):
        yk = 2 - k + off
        if q in ("PN", "PNS"):
            c2.plot([float(r[q + "_lower"]["estimate"]), float(r[q + "_upper"]["estimate"])], [yk, yk],
                    color=col, alpha=0.18, lw=6, solid_capstyle="butt")
        c2.plot([float(r[q]["CI_low"]), float(r[q]["CI_high"])], [yk, yk], color=col, lw=1.2)
        c2.plot(float(r[q]["estimate"]), yk, "o", ms=3.5, color=col,
                label=(spec if spec != "linear calendar trend" else "trend-adjusted (preferred)") if k == 0 else None)
c2.set_yticks([2, 1, 0]); c2.set_yticklabels(["PN", "PS", "PNS"])
c2.set_xscale("log"); c2.set_xlim(0.002, 1)
c2.set_xlabel("probability, log scale\n(shaded: bounds w/o monotonicity)")
c2.set_title("(b) Q2 Layer-3 quantities for compliers"); c2.legend(fontsize=7, loc="lower right")
c2.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "q2_blast_layer3.pdf"))
plt.close(fig)

print("figures written to", FIG)
