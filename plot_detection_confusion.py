import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(r"C:\Users\ksharma12\Desktop\Walnut-detection")

def load_metrics(path):
    data = json.loads(path.read_text())
    m = data["metrics"]
    return m["tp"], m["fp"], m["fn"]

def plot_cm(tp, fp, fn, title, out_path):
    # Detection-level matrix: rows=GT, cols=Prediction
    # GT walnut: TP (detected) vs FN (missed)
    # No GT at det location: FP
    cm = np.array([[tp, fn], [fp, 0]])
    labels = ["GT: walnut", "GT: none"]
    pred_labels = ["Pred: walnut", "Pred: none"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=pred_labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")

datasets = [
    ("Glenn", WORKSPACE / "evaluation_results_Glenn_best_precision.json"),
    ("Nickles", WORKSPACE / "evaluation_results_Nickles_best_precision.json"),
]

for name, json_path in datasets:
    tp, fp, fn = load_metrics(json_path)
    plot_cm(tp, fp, fn, f"{name} test (stride=8, thr=0.48, eps=26, nms=16)",
            WORKSPACE / f"confusion_matrix_{name}.png")