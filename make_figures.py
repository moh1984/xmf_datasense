"""Draw Figures 3 and 4 of the paper from the stored results (300 dpi PNG and vector PDF).

    python make_figures.py            # writes figures/fig3_error_tradeoff.* and figures/fig4_sensor_attribution.*

Figure 3 uses results2/curves_10s_nested.json and results2/curves_1s.json (written by analyze2.py).
Figure 4 uses the SHAP summaries stored in results/res_10s_capture.json and results/res_1s_capture_merged.json (P2).
Figures 1 and 2 are schematics with no data behind them.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
BLUE, GRAY = "#2a78d6", "#a8a89c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(*p):
    return json.load(open(os.path.join(HERE, *p)))


def fig3():
    budgets = ["0.001", "0.0025", "0.005", "0.01", "0.02", "0.05"]
    x = [float(b) * 100 for b in budgets]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, (title, f) in zip(axes, [("10-s windows", "curves_10s_nested.json"), ("1-s windows", "curves_1s.json")]):
        c = load("results2", f)
        for name, label, col in [("XMF (fixed config)", "XMF", BLUE), ("XGBoost", "XGBoost", GRAY)]:
            y = [c[name]["fnr_at_fpr"][b] * 100 for b in budgets]
            ax.plot(x, y, "o-", color=col, label=label, ms=3.5, lw=1.6)
            ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=col)
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5"])
        ax.set_ylim(0, None); ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("False-alarm budget, FPR (%, log scale)"); ax.grid(axis="y", lw=0.4, alpha=0.5)
    axes[0].set_ylabel("Attack windows missed, FNR (%)"); axes[0].legend(frameon=False)
    fig.tight_layout(); save(fig, "fig3_error_tradeoff")


def sensor_share(res):
    sh = [f["_shap"] for f in res["folds"].values() if "_shap" in f]
    classes = list(sh[0]["per_class"])
    per = {c: 100 * np.mean([sum(v for g, v in s["per_class"][c].items() if g.startswith("Sensor")) for s in sh]) for c in classes}
    overall = 100 * np.mean([sum(v for g, v in s["overall"].items() if g.startswith("Sensor")) for s in sh])
    return per, overall


def fig4():
    p10, o10 = sensor_share(load("results", "res_10s_capture.json"))
    p1, o1 = sensor_share(load("results", "res_1s_capture_merged.json"))
    order = sorted(p10, key=lambda c: p10[c])
    names = {"mitm": "MITM", "ddos": "DDoS", "dos": "DoS"}
    y = np.arange(len(order)); h = 0.38
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.barh(y + h / 2, [p10[c] for c in order], h, color=BLUE, label=f"10-s windows (all classes {o10:.1f}%)")
    ax.barh(y - h / 2, [p1[c] for c in order], h, color="#b7d1f3", label=f"1-s windows (all classes {o1:.1f}%)")
    for i, c in enumerate(order):
        ax.text(p10[c] + 0.15, i + h / 2, f"{p10[c]:.1f}%", va="center", fontsize=8)
        ax.text(p1[c] + 0.15, i - h / 2, f"{p1[c]:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([names.get(c, c.capitalize()) for c in order])
    ax.set_xlabel("Share of TreeSHAP attribution from sensor-log features (%)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1); ax.set_xlim(0, max(max(p10.values()), max(p1.values())) * 1.15); fig.tight_layout(); save(fig, "fig4_sensor_attribution")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(OUT, name + ".png/.pdf"))


if __name__ == "__main__":
    fig3(); fig4()
