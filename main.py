"""
Multi-Crop Greenhouse Growth Monitoring — Main Pipeline
========================================================
Evaluates all 3 crops and generates comparison charts + report.
Run: python main.py
"""

import os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from classifier import classify_image, extract_features, CROP_STAGES

IMAGES_DIR = "images"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CROP_COLORS = {
    "tomato": "#e05040",
    "chilli": "#f0a030",
    "corn":   "#e3b341",
}
STAGE_PALETTE = ["#6fcf6f", "#228B22", "#FFD700", "#DC143C"]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_all():
    data = []
    for crop, info in CROP_STAGES.items():
        for stage in info["stages"]:
            folder = os.path.join(IMAGES_DIR, crop, stage.lower())
            if not os.path.isdir(folder):
                continue
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".jpg",".jpeg",".png")):
                    data.append({"path": os.path.join(folder, f),
                                 "crop": crop,
                                 "true_stage": stage})
    return data


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(data):
    results, correct = [], 0
    for item in data:
        try:
            res = classify_image(item["path"], item["crop"])
            ok = res["predicted_stage"] == item["true_stage"]
            if ok: correct += 1
            results.append({**item, "predicted_stage": res["predicted_stage"],
                             "correct": ok, "features": res["color_features"],
                             "scores": res["confidence_scores"]})
        except Exception as e:
            print(f"  Error: {e}")
    acc = correct / len(results) * 100 if results else 0
    return results, acc


# ── Chart 1: Sample images ────────────────────────────────────────────────────
def plot_samples(results):
    crops = list(CROP_STAGES.keys())
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("Sample Images — All 3 Crops × 4 Growth Stages",
                 color="white", fontsize=14, fontweight="bold")

    for ci, crop in enumerate(crops):
        stages = CROP_STAGES[crop]["stages"]
        samples = {r["true_stage"]: r for r in results if r["crop"] == crop}
        for si, stage in enumerate(stages):
            ax = axes[ci][si]
            ax.set_facecolor("#16213e")
            if stage in samples:
                r = samples[stage]
                img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                ok = "OK" if r["correct"] else "MISS"
                col = "#6fcf6f" if r["correct"] else "#f85149"
                ax.set_title(f"{stage}\n[{ok}]", color=col, fontsize=9, fontweight="bold")
            ax.axis("off")
            if si == 0:
                info = CROP_STAGES[crop]
                ax.set_ylabel(f"{info['emoji']} {crop.capitalize()}",
                              color=CROP_COLORS[crop], fontsize=10,
                              fontweight="bold", rotation=0, labelpad=55)

    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "1_sample_images.png")
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(); print(f"  Saved: {p}")


# ── Chart 2: Per-crop accuracy comparison ────────────────────────────────────
def plot_crop_accuracy(results):
    crops = list(CROP_STAGES.keys())
    crop_acc = {}
    for crop in crops:
        sub = [r for r in results if r["crop"] == crop]
        crop_acc[crop] = sum(r["correct"] for r in sub) / len(sub) * 100 if sub else 0

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("Per-Stage Accuracy — Each Crop",
                 color="white", fontsize=14, fontweight="bold")

    for ax, crop in zip(axes, crops):
        ax.set_facecolor("#16213e")
        stages = CROP_STAGES[crop]["stages"]
        stage_acc = []
        for stage in stages:
            sub = [r for r in results if r["crop"] == crop and r["true_stage"] == stage]
            stage_acc.append(sum(r["correct"] for r in sub) / len(sub) * 100 if sub else 0)

        bars = ax.bar(stages, stage_acc, color=STAGE_PALETTE[:len(stages)],
                      edgecolor="white", linewidth=0.6)
        ax.set_ylim(0, 115)
        ax.set_title(f"{CROP_STAGES[crop]['emoji']} {crop.capitalize()}\nOverall: {crop_acc[crop]:.1f}%",
                     color=CROP_COLORS[crop], fontsize=12, fontweight="bold")
        ax.tick_params(colors="white", labelsize=9)
        ax.set_xticklabels(stages, rotation=20, ha="right", color="white")
        ax.spines[:].set_color("#444")
        ax.axhline(y=np.mean(stage_acc), color="cyan", linestyle="--", linewidth=1)
        for bar, acc in zip(bars, stage_acc):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f"{acc:.0f}%", ha="center", color="white", fontsize=9, fontweight="bold")

    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "2_per_crop_accuracy.png")
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(); print(f"  Saved: {p}")


# ── Chart 3: Color feature comparison across crops ────────────────────────────
def plot_color_features(results):
    crops = list(CROP_STAGES.keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("Color Feature Ratios per Stage — Each Crop",
                 color="white", fontsize=14, fontweight="bold")

    for ax, crop in zip(axes, crops):
        ax.set_facecolor("#16213e")
        stages = CROP_STAGES[crop]["stages"]
        x = np.arange(len(stages))
        w = 0.25
        g_avg = [np.mean([r["features"]["green_ratio"]  for r in results if r["crop"]==crop and r["true_stage"]==s]) for s in stages]
        y_avg = [np.mean([r["features"]["yellow_ratio"] for r in results if r["crop"]==crop and r["true_stage"]==s]) for s in stages]
        r_avg = [np.mean([r["features"]["red_ratio"]    for r in results if r["crop"]==crop and r["true_stage"]==s]) for s in stages]

        ax.bar(x - w, g_avg, w, label="Green",  color="#32CD32", alpha=0.9)
        ax.bar(x,     y_avg, w, label="Yellow", color="#FFD700", alpha=0.9)
        ax.bar(x + w, r_avg, w, label="Red",    color="#DC143C", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=20, ha="right", color="white", fontsize=8)
        ax.set_title(f"{CROP_STAGES[crop]['emoji']} {crop.capitalize()}",
                     color=CROP_COLORS[crop], fontsize=12, fontweight="bold")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444")
        ax.legend(facecolor="#0f3460", labelcolor="white", fontsize=8)

    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "3_color_features.png")
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(); print(f"  Saved: {p}")


# ── Chart 4: Overall accuracy summary bar ─────────────────────────────────────
def plot_overall_summary(results, overall_acc):
    crops = list(CROP_STAGES.keys())
    crop_acc = {}
    for crop in crops:
        sub = [r for r in results if r["crop"] == crop]
        crop_acc[crop] = sum(r["correct"] for r in sub) / len(sub) * 100 if sub else 0

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    labels = [f"{CROP_STAGES[c]['emoji']} {c.capitalize()}" for c in crops]
    accs   = [crop_acc[c] for c in crops]
    colors = [CROP_COLORS[c] for c in crops]

    bars = ax.bar(labels, accs, color=colors, edgecolor="white", linewidth=0.8, width=0.4)
    ax.set_ylim(0, 115)
    ax.axhline(overall_acc, color="cyan", linestyle="--", linewidth=1.5,
               label=f"Overall: {overall_acc:.1f}%")
    ax.set_title("Overall Classification Accuracy — 3 Crops",
                 color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white", labelsize=12)
    ax.legend(facecolor="#0f3460", labelcolor="white", fontsize=11)
    ax.spines[:].set_color("#444")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{acc:.1f}%", ha="center", color="white", fontsize=13, fontweight="bold")

    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "4_overall_accuracy.png")
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(); print(f"  Saved: {p}")


# ── Chart 5: Confusion matrices ───────────────────────────────────────────────
def plot_confusion_matrices(results):
    crops = list(CROP_STAGES.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("Confusion Matrices — Per Crop", color="white", fontsize=14, fontweight="bold")

    for ax, crop in zip(axes, crops):
        stages = CROP_STAGES[crop]["stages"]
        n = len(stages)
        idx = {s: i for i, s in enumerate(stages)}
        mat = np.zeros((n, n), dtype=int)
        for r in results:
            if r["crop"] == crop:
                t, p = r["true_stage"], r["predicted_stage"]
                if t in idx and p in idx:
                    mat[idx[t]][idx[p]] += 1
        im = ax.imshow(mat, cmap="YlOrRd")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(stages, color="white", rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(stages, color="white", fontsize=9)
        ax.set_xlabel("Predicted", color="white"); ax.set_ylabel("True", color="white")
        ax.set_title(f"{CROP_STAGES[crop]['emoji']} {crop.capitalize()}",
                     color=CROP_COLORS[crop], fontsize=11, fontweight="bold")
        ax.tick_params(colors="white")
        for i in range(n):
            for j in range(n):
                col = "black" if mat[i,j] > mat.max() * 0.5 else "white"
                ax.text(j, i, str(mat[i,j]), ha="center", va="center",
                        color=col, fontsize=12, fontweight="bold")

    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "5_confusion_matrices.png")
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(); print(f"  Saved: {p}")


# ── Text report ───────────────────────────────────────────────────────────────
def save_report(results, overall_acc):
    lines = [
        "=" * 65,
        "  GREENHOUSE CROP GROWTH MONITORING SYSTEM",
        "  Multi-Crop Color-Based Growth Stage Classifier",
        "=" * 65,
        f"\n  Crops    : Tomato, Chilli, Corn",
        f"  Algorithm: HSV Color Space Segmentation",
        f"  Images   : {len(results)} total ({len(results)//3} per crop)",
        f"  Overall Accuracy: {overall_acc:.1f}%",
        "\n  " + "-" * 55,
    ]
    for crop in CROP_STAGES:
        sub = [r for r in results if r["crop"] == crop]
        c_acc = sum(r["correct"] for r in sub) / len(sub) * 100 if sub else 0
        lines.append(f"\n  {CROP_STAGES[crop]['emoji']}  {crop.upper()} — {c_acc:.1f}%")
        for stage in CROP_STAGES[crop]["stages"]:
            st_sub = [r for r in sub if r["true_stage"] == stage]
            ok = sum(r["correct"] for r in st_sub)
            lines.append(f"      {stage:<15}: {ok}/{len(st_sub)} = {ok/len(st_sub)*100:.1f}%")

    lines += [
        "\n  " + "-" * 55,
        "\n  Output files:",
        "    results/1_sample_images.png",
        "    results/2_per_crop_accuracy.png",
        "    results/3_color_features.png",
        "    results/4_overall_accuracy.png",
        "    results/5_confusion_matrices.png",
        "\n" + "=" * 65,
    ]
    p = os.path.join(RESULTS_DIR, "report.txt")
    with open(p, "w") as f: f.write("\n".join(lines))
    print(f"  Saved: {p}")
    print("\n" + "\n".join(lines))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n🌱 Multi-Crop Greenhouse Growth Monitoring System")
    print("   Crops: Tomato | Chilli | Corn")
    print("=" * 60)

    data = load_all()
    if not data:
        print("\n  Run generate_dataset.py first!\n"); sys.exit(1)
    print(f"\n  Loaded {len(data)} images")

    print("\n  Running classifier...")
    results, overall_acc = evaluate(data)
    print(f"  Overall Accuracy: {overall_acc:.1f}%")

    print("\n  Generating charts...")
    plot_samples(results)
    plot_crop_accuracy(results)
    plot_color_features(results)
    plot_overall_summary(results, overall_acc)
    plot_confusion_matrices(results)
    save_report(results, overall_acc)

    print("\n✅ Done! Check the results/ folder.")
    print("=" * 60)

if __name__ == "__main__":
    main()
