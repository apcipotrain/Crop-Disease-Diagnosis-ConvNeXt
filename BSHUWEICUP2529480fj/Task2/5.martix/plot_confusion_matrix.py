import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

labels = np.load("task2_labels.npy")
preds  = np.load("task2_preds.npy")

cm = confusion_matrix(labels, preds, normalize='true')

plt.figure(figsize=(16, 14))
plt.imshow(cm, cmap="Purples")
plt.title("Task2 61-Class Confusion Matrix", fontsize=18)
plt.xlabel("Predicted Label", fontsize=14)
plt.ylabel("True Label", fontsize=14)
plt.colorbar()

plt.savefig("task2_confusion_matrix.png", dpi=300)
plt.show()
