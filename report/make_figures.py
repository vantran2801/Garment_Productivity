"""Create the figures used in the paper.

Run from the project folder:
    python report/make_figures.py

The script first runs sections 1 to 4 of garment_analysis.ipynb, so every number
comes from the same code as the notebook. It then draws print-sized figures into
report/figures/ and prints the extra checks reported in the paper.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join("report", "figures")
os.makedirs(OUT, exist_ok=True)

# ---------- run the notebook code ----------
notebook = json.load(open("garment_analysis.ipynb", encoding="utf-8"))
env = {"display": lambda *args: None}
show, to_csv = plt.show, pd.DataFrame.to_csv
plt.show = lambda *args, **kwargs: plt.close("all")
pd.DataFrame.to_csv = lambda *args, **kwargs: None  # do not rewrite the data file
for cell in notebook["cells"]:
    if "".join(cell["source"]).startswith("# 5."):  # robustness checks are not plotted
        break
    if cell["cell_type"] == "code":
        exec("".join(cell["source"]), env)
        plt.close("all")
plt.show, pd.DataFrame.to_csv = show, to_csv

df = env["df"]
X_test, y_test = env["X_test"], env["y_test"]
shap, shap_values = env["shap"], env["shap_values"]
rf_prob = env["rf_prob"]

# ---------- common style ----------
BLUE, ORANGE, GREY = "#2166ac", "#d6604d", "#9a9a9a"  # blue = met, orange = not met
GREEN, PURPLE = "#1b7837", "#7b3294"                  # sewing, finishing
DARK, BROWN = "#333333", "#8c6d31"                    # Random Forest, Logistic Regression
NAMES = {"incentive": "Incentive", "no_of_workers": "Number of workers", "smv": "SMV",
         "over_time": "Overtime", "targeted_productivity": "Targeted productivity",
         "idle_time": "Idle time", "idle_men": "Idle workers", "no_of_style_change": "Style changes"}
WIDTH = 3.45  # inches, one IEEE column
plt.rcdefaults()
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
})


def nice(column):
    """Readable label for a model column."""
    if column.startswith("team_"):
        return "Team " + column[5:]
    if column.startswith("day_"):
        return column[4:]
    if column.startswith("department_"):
        return "Dept: " + column[11:]
    return NAMES.get(column, column)


def save(name):
    plt.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close("all")


def box(ax, x, y, w, h, text, color="#eaf1f8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=color, ec=BLUE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8})


# ---------- Fig: workflow ----------
fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
steps = [
    "Raw data: 1,197 rows, 15 columns",
    "Cleaning: fix types and labels,\nremove 1 row (1,196 rows)",
    "Label: met_target = 1 if actual ≥ target",
    "RQ1: compare shares by department,\nteam and weekday",
    "RQ2: train Jan-Feb (984), test March (212),\nthen robustness checks",
    "RQ3: SHAP + permutation importance,\nthen check against the raw data",
]
for i, text in enumerate(steps):
    y = 0.865 - i * 0.17
    box(ax, 0.08, y, 0.84, 0.115, text)
    if i < len(steps) - 1:
        arrow(ax, (0.5, y - 0.008), (0.5, y - 0.048))
save("fig_workflow")

# ---------- Fig: how random forest and SHAP work ----------
fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(0, 1)
ax.axis("off")
box(ax, 0.20, 0.87, 0.60, 0.11, "One team-day: 28 input features")
for x, label in [(0.00, "Tree 1\n(own sample)"), (0.30, "Tree 2\n(own sample)"), (0.74, "Tree 300\n(own sample)")]:
    box(ax, x, 0.58, 0.26, 0.15, label)
    arrow(ax, (0.5, 0.86), (x + 0.13, 0.745))
    arrow(ax, (x + 0.13, 0.57), (0.5, 0.465))
ax.text(0.65, 0.655, ". . .", ha="center", va="center", fontsize=11)
box(ax, 0.12, 0.34, 0.76, 0.11, "Average of 300 probabilities of 'met'")
arrow(ax, (0.5, 0.33), (0.5, 0.245))
box(ax, 0.00, 0.04, 1.00, 0.19,
    "SHAP splits that probability:\nprediction = base value\n+ sum of 28 feature contributions", "#fdeee9")
save("fig_method")

# ---------- Fig: SHAP worked example ----------
predicted = env["rf_pred"]
row = int(np.where((predicted == 0) & (y_test.values == 0))[0][0])  # first correct "not met" row
base = float(np.ravel(env["explainer"].expected_value)[1])
contrib = pd.Series(shap_values[row], index=X_test.columns)
order = contrib.abs().sort_values(ascending=False).index
top = contrib[order[:5]]
labels = [f"{nice(name)} = {X_test.iloc[row][name]:g}" for name in top.index]
labels.append("other 23 features")
values = list(top.values) + [contrib[order[5:]].sum()]

fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
level = base
for i, value in enumerate(values):
    ax.barh(i, value, left=level, color=BLUE if value > 0 else ORANGE)
    ax.text(max(level, level + value) + 0.008, i, f"{value:+.3f}", va="center", fontsize=7)
    level += value
ax.axvline(base, color=GREY, linestyle="--", lw=0.8, label=f"base value {base:.3f}")
ax.axvline(level, color="black", linestyle=":", lw=1, label=f"prediction {level:.3f}")
ax.set_yticks(range(len(values)), labels)
ax.invert_yaxis()
low = min(level, base) - 0.05
ax.set_xlim(low, max(base, level) + 0.12)
ax.set_xlabel("Predicted probability of meeting the target")
ax.legend(loc="upper center", bbox_to_anchor=(0.35, 1.17), ncol=2, frameon=False)
save("fig_shap_example")
print("worked example: date", df.loc[X_test.index[row], "date"].date(),
      "| department", df.loc[X_test.index[row], "department"], "| team", df.loc[X_test.index[row], "team"])
print("  base", round(base, 3), "prediction", round(level, 3), "rf_prob", round(float(rf_prob[row]), 3))
print("  contributions", [(lab, round(float(v), 3)) for lab, v in zip(labels, values)])

# ---------- Fig: gap histogram ----------
edges = np.round(np.arange(-20, 23) * 0.03, 2)
fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
ax.hist([df[df["met_target"] == 0]["gap"], df[df["met_target"] == 1]["gap"]], bins=edges,
        stacked=True, color=[ORANGE, BLUE], label=["not met", "met"])
ax.axvline(0, color="black", linestyle="--", lw=0.8, label="target")
ax.set_xlabel("Actual minus targeted productivity")
ax.set_ylabel("Team-days")
ax.legend(frameon=False)
save("fig_gap")

# ---------- Fig: team ----------
rate_team = df.groupby("team", observed=True)["met_target"].mean().sort_values()
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
bars = ax.barh([f"Team {t}" for t in rate_team.index], rate_team.values, color=BLUE)
for i, value in enumerate(rate_team.values):
    ax.text(0.02, i, f"{value:.2f}", va="center", color="white", fontsize=7)
overall = df["met_target"].mean()
ax.axvline(overall, ymax=0.93, color="black", linestyle="--", lw=0.8)
ax.text(overall, 11.8, f"overall {overall:.2f}", ha="center", fontsize=7)
ax.set_xlim(0, 1)
ax.set_ylim(-0.6, 12.4)
ax.set_xlabel("Share of team-days meeting the target")
save("fig_team")

# ---------- Fig: department x day ----------
table = env["table"]
fig, ax = plt.subplots(figsize=(WIDTH, 1.5))
sns.heatmap(table, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax,
            xticklabels=[d[:3] for d in table.columns], cbar_kws={"label": "Share met"})
ax.set_xlabel("")
ax.set_ylabel("")
ax.tick_params(axis="y", rotation=0)
save("fig_heatmap")

# ---------- Fig: ROC ----------
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
auc = env["results"]["ROC-AUC"]
ax.plot(env["fpr_lr"], env["tpr_lr"], color=BROWN, label=f"Logistic Regression (AUC {auc[0]:.3f})")
ax.plot(env["fpr_rf"], env["tpr_rf"], color=DARK, label=f"Random Forest (AUC {auc[1]:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, label="Random guess")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(loc="lower right", frameon=False)
save("fig_roc")

# ---------- Fig: confusion matrices ----------
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.65), sharey=True)
for ax, cm, name in zip(axes, [env["cm_lr"], env["cm_rf"]], ["Logistic Regression", "Random Forest"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, vmin=0, vmax=160,
                xticklabels=["not met", "met"], yticklabels=["not met", "met"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
plt.tight_layout()
save("fig_confusion")

# ---------- Fig: SHAP vs permutation ----------
compare = env["compare"].sort_values("shap", ascending=False).head(10).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
axes[0].barh([nice(c) for c in compare.index], compare["shap"], color=DARK)
axes[0].set_xlabel("Mean |SHAP value|")
axes[1].barh([nice(c) for c in compare.index], compare["perm_auc_drop"], color=GREY)
axes[1].set_xlabel("Permutation:\nAUC drop")
axes[1].axvline(0, color="black", lw=0.6)
plt.tight_layout()
save("fig_importance")

# ---------- Fig: beeswarm ----------
np.random.seed(0)  # fixes the vertical jitter of the points
shap.summary_plot(shap_values, X_test.rename(columns=nice), max_display=10, show=False,
                  plot_size=(4.2, 3.4), cmap=plt.get_cmap("viridis"))
for ax in plt.gcf().axes:
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
plt.gcf().axes[0].set_xlabel("SHAP value (effect on probability of 'met')", fontsize=9)
save("fig_beeswarm")

# ---------- Fig: dependence, coloured by department ----------
test_dept = df.loc[X_test.index, "department"]
fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.3))
for ax, col in zip(axes, ["incentive", "no_of_workers"]):
    j = list(X_test.columns).index(col)
    for dept, color, marker in [("finishing", PURPLE, "x"), ("sewing", GREEN, "o")]:
        mask = (test_dept == dept).values
        ax.scatter(X_test[col][mask], shap_values[mask, j], s=9, color=color, marker=marker, label=dept)
    ax.axhline(0, color=GREY, lw=0.7, linestyle="--")
    ax.set_xlabel(nice(col))
    ax.set_ylabel("SHAP value")
axes[0].set_xlim(-5, 200)
axes[0].legend(frameon=False, loc="lower right")
plt.tight_layout()
save("fig_dependence")

# ---------- extra checks reported in the paper ----------
print()
print("Near target (|gap| < 0.005) by department:",
      df[df["gap"].abs() < 0.005]["department"].value_counts().to_dict())
for threshold in [0, 0.005]:
    share = (df["gap"] >= threshold).groupby(df["department"]).mean().round(3)
    print(f"Share with gap >= {threshold}:", share.to_dict())
print("Median gap:", df.groupby("department")["gap"].median().round(4).to_dict())
print("Mean gap:", df.groupby("department")["gap"].mean().round(4).to_dict())
hidden = X_test[X_test["incentive"] > 200]
print("Test rows with incentive > 200:", len(hidden), df.loc[hidden.index, "department"].unique(),
      hidden["incentive"].min(), hidden["incentive"].max())
print("RF correct:", int((env["rf_pred"] == y_test).sum()), "| baseline correct:", int(y_test.sum()),
      "| test rows:", len(y_test))
print(env["results"].round(3).to_string(index=False))
print(env["random_results"].round(3).to_string(index=False))
print(env["compare"].head(10).round(3).to_string())
print(env["check"].round(3).to_string())

print("versions:", "pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__,
      "| seaborn", sns.__version__, "| scikit-learn", sklearn.__version__, "| shap", shap.__version__)
