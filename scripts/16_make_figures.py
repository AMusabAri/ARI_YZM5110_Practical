"""Raporun şekillerini yalnızca results/ altındaki kayıtlı dosyalardan üretir. Veri veya model gerekmez.

Kullanım: python scripts/16_make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
MAIN, ALERT, QUIET = "#007C99", "#E4572E", "#B4BFC3"
INK, MUTED, GRID = "#191919", "#5F6B6F", "#E7E7E7"
EVENTS = {"california_wildfires": "California wildfires", "hurricane_harvey": "Hurricane Harvey",
          "hurricane_irma": "Hurricane Irma", "hurricane_maria": "Hurricane Maria",
          "iraq_iran_earthquake": "Iraq-Iran earthquake", "mexico_earthquake": "Mexico earthquake",
          "srilanka_floods": "Sri Lanka floods"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#C2C2C2", "svg.fonttype": "none",
                     "svg.hashsalt": "yzm5110"})


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def frame(axis, label):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0)
    axis.xaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_xlabel(label)


def bars(axis, names, values, colors, label, text, limit):
    axis.barh(range(len(names)), values, height=0.62, color=colors)
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_xlim(0, limit)
    for i, v in enumerate(values):
        axis.text(v + limit * 0.012, i, text.format(v), va="center", fontsize=8.5, zorder=5,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    frame(axis, label)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = read("test_results.json")

    names = {"majority": "Majority class", "mlp_text": "Text only (MLP)", "mlp_image": "Image only (MLP)",
             "lr_joint": "Joint logistic regression", "mlp_joint": "Joint MLP", "final_base": "Final classifier"}
    figure, axis = plt.subplots(figsize=(6.4, 2.6))
    bars(axis, list(names.values()), [test["models"][k]["macro_f1"]["mean"] for k in names],
         [QUIET] * 3 + [MAIN] * 3, "Macro-F1 on 2,237 test posts", "{:.3f}", 0.75)
    save(figure, "classification")

    pairs = {"D5 - D4": "Confidence only (D4), main test", "D5 - D1": "Lowest confidence (D1)", "D5 - D2": "Entropy (D2)",
             "D5 - D6_only_R_states": "Confidence + state probabilities", "D5 - D6_no_R_clip": "D5 without CLIP similarity"}
    figure, axis = plt.subplots(figsize=(6.4, 2.5))
    for i, key in enumerate(pairs):
        entry = test["deferral"]["comparisons"][key]["0.2"]
        low, high = (100 * v for v in entry["ci95"])
        color = MAIN if high < 0 else MUTED
        axis.plot([low, high], [i, i], color=color, linewidth=2)
        axis.plot(100 * entry["difference"], i, "o", color=color, markersize=7)
        axis.text(1.05, i, f"{100 * entry['difference']:+.2f}  [{low:.2f}, {high:.2f}]", va="center", fontsize=8.5)
    axis.axvline(0, color=INK, linewidth=0.9)
    axis.axvline(-1, color=ALERT, linewidth=0.9, linestyle=(0, (4, 3)))
    axis.text(-1.04, -0.62, "1-point margin", ha="right", fontsize=8, color=MUTED)
    axis.set_yticks(range(len(pairs)), pairs.values())
    axis.set_ylim(len(pairs) - 0.5, -0.9)
    axis.set_xlim(-2.8, 2.6)
    axis.set_xticks([-2, -1, 0, 1])
    frame(axis, "Error of D5 minus error of the alternative, percentage points (20% budget)")
    save(figure, "deferral_differences")

    conditions = {"clean": "Clean", "jpeg_3": "Strongest JPEG", "lowres_3": "Strongest low resolution", "blur_3": "Strongest blur",
                  "truncate_50": "Half of the text", "truncate_25": "Quarter of the text",
                  "swap_same_event": "Wrong image, same disaster", "swap_other_event": "Wrong image, other disaster"}
    stress = test["stress"]["conditions"]
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for axis, key, color, label in ((axes[0], "deferral_rate_fixed_threshold", MAIN, "Sent to a human (%)"),
                                    (axes[1], "automatic_error_fixed_threshold", ALERT, "Wrong automatic decisions (%)")):
        bars(axis, list(conditions.values()), [100 * stress[c]["D5"][key] for c in conditions], color, label, "{:.1f}", 78)
    axes[1].tick_params(labelleft=False)
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(conditions) - 0.4, -0.6)
    save(figure, "unreliable_inputs")

    events = read("e5_dev.json")["events"]
    figure, axis = plt.subplots(figsize=(6.4, 2.7))
    rates = [100 * events[k]["methods"]["D5"]["deferral_rate_fixed_threshold"] for k in EVENTS]
    bars(axis, list(EVENTS.values()), rates, MAIN, "Posts sent to a human at a threshold meant for 20% (%)", "{:.1f}", 38)
    axis.axvline(20, color=ALERT, linewidth=1.2, linestyle=(0, (4, 3)))
    save(figure, "unseen_disasters")

    failures = read("failure_analysis.json")["error_by_true_state"]
    order = ["image_only", "text_only", "neither", "both"]
    figure, axis = plt.subplots(figsize=(6.4, 1.9))
    bars(axis, [f"{k} (n={failures[k]['posts']})" for k in order], [100 * failures[k]["error"] for k in order],
         [ALERT] + [QUIET] * 3, "Wrong automatic decisions by true state (%)", "{:.1f}", 100)
    save(figure, "error_by_state")
    print("şekiller:", OUT)


if __name__ == "__main__":
    main()
