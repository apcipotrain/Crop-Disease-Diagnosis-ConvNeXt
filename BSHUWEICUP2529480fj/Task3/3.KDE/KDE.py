import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("predicted_results_task3.csv")

classes = {
    0: "Healthy",
    1: "Mild",
    2: "Moderate",
    3: "Severe"
}

# 手动指定配色（与你发的图一致）
colors = {
    0: "#ff7f0e",  # orange
    1: "#1f77b4",  # blue
    2: "#2ca02c",  # green
    3: "#FFD700"   # gold
}

plt.figure(figsize=(10,6))

for cls, label in classes.items():
    subset = df[df["true_class"] == cls]["pred_score"]
    if len(subset) > 0:
        subset.plot(
            kind="density",
            label=label,
            linewidth=2.5,
            color=colors[cls]
        )

plt.title("KDE of Predicted Scores by True Class", fontsize=16)
plt.xlabel("Predicted Score", fontsize=14)
plt.ylabel("Density", fontsize=14)
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig("kde_plot_task3_colored.png", dpi=300)
plt.show()
