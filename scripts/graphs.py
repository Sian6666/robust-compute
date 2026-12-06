import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


# ============================================================
# 1. GSM8K — SELECTIVE COMPUTATION
# ============================================================

labels = ["Always STOP", "Always REASON", "Quality Oracle"]
accuracy = [0.206, 0.708, 0.746]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(labels, accuracy, width=0.65)

ax.set_title(
    "GSM8K — Selective computation",
    loc="left",
    fontsize=16,
    fontweight="bold",
)
ax.text(
    0.0, 1.02,
    "Accuracy across 500 evaluated tasks.",
    transform=ax.transAxes,
    fontsize=11,
)

ax.set_ylim(0, 0.85)
ax.set_yticks(np.arange(0, 0.81, 0.2))
ax.yaxis.set_major_formatter(PercentFormatter(1.0))

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

# Optional value labels
for bar, value in zip(bars, accuracy):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.015,
        f"{value:.1%}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig("gsm8k_selective_computation.png", dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# 2. HOTPOTQA — QUALITY BY INFERENCE ACTION
# ============================================================

actions = ["STOP / BASE", "REASON", "RETRIEVE"]

exact_match = [0.230, 0.090, 0.410]
token_f1 = [0.2806, 0.1091, 0.4631]

x = np.arange(len(actions))
width = 0.42

fig, ax = plt.subplots(figsize=(10, 6))

bars_em = ax.bar(
    x - width / 2,
    exact_match,
    width,
    label="Exact match",
)

bars_f1 = ax.bar(
    x + width / 2,
    token_f1,
    width,
    label="Token F1",
)

ax.set_title(
    "HotpotQA — Quality by inference action",
    loc="left",
    fontsize=16,
    fontweight="bold",
)
ax.text(
    0.0, 1.02,
    "100-task heterogeneous-action experiment.",
    transform=ax.transAxes,
    fontsize=11,
)

ax.set_xticks(x)
ax.set_xticklabels(actions)

ax.set_ylim(0, 0.60)
ax.set_yticks([0, 0.15, 0.30, 0.45, 0.60])
ax.yaxis.set_major_formatter(PercentFormatter(1.0))

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=2,
    frameon=False,
)

# Optional value labels
for bars in (bars_em, bars_f1):
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

plt.tight_layout()
plt.savefig("hotpotqa_action_quality.png", dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# 3. HOTPOTQA — QUALITY ORACLE ACTION SELECTION
# ============================================================

oracle_labels = ["REASON", "RETRIEVE", "STOP"]
oracle_values = [6, 33, 61]

fig, ax = plt.subplots(figsize=(8, 7))

wedges, _ = ax.pie(
    oracle_values,
    startangle=90,
    counterclock=True,
    wedgeprops={
        "width": 0.45,
        "edgecolor": "black",
        "linewidth": 2,
    },
)

ax.set_title(
    "HotpotQA — Quality-oracle action selection",
    loc="left",
    fontsize=16,
    fontweight="bold",
    pad=25,
)

ax.text(
    0.0, 1.02,
    "Action selected by the F1 quality oracle across 100 tasks.",
    transform=ax.transAxes,
    fontsize=11,
)

ax.legend(
    wedges,
    [f"{label} ({value}%)"
     for label, value in zip(oracle_labels, oracle_values)],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    frameon=False,
)

ax.axis("equal")

plt.tight_layout()
plt.savefig("hotpotqa_oracle_selection.png", dpi=300, bbox_inches="tight")
plt.show()