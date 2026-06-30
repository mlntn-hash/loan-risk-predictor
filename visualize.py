import matplotlib.pyplot as plt



def plot_confusion_matrix(cm, labels, save_path="output/confusion_matrix.png" ):
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(save_path)
    print("Saved to", save_path)

from sklearn.metrics import roc_curve, auc

def plot_roc_curve(y_true, proba, auc_score, save_path="output/roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, proba)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"Model (AUC={auc_score:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print("Saved to", save_path)