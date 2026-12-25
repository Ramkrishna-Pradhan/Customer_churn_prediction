
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from pathlib import Path

from tensorflow.keras.models import load_model #type:ignore

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "saved_models"
REPORT_DIR = ROOT_DIR / "reports"


def evaluate_model():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load test data
    data = np.load( MODEL_DIR / "processed_data.npz")

    X_test = data["X_test"]
    y_test = data["y_test"]

    # Load trained model
    model = load_model(MODEL_DIR / "churn_model.keras")

    # Predict probabilities
    y_probability = model.predict(X_test,verbose=0).ravel()

    # Initial classification threshold
    threshold = 0.5
    y_pred = (y_probability >= threshold).astype(int)



    # Calculate metrics
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_test, y_probability))
    print("PR-AUC:", average_precision_score(y_test, y_probability))


    print("\nClassification Report:")
    print(classification_report(y_test,y_pred,target_names=["No Churn", "Churn"],zero_division=0))


    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["No Churn", "Churn"],yticklabels=["No Churn", "Churn"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(REPORT_DIR / "confusion_matrix.png")
    plt.show()


    # ROC curve
    RocCurveDisplay.from_predictions(y_test,y_probability)

    plt.title("ROC Curve")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "roc_curve.png")
    plt.show()


    # Precision-Recall curve
    PrecisionRecallDisplay.from_predictions( y_test,y_probability)

    plt.title("Precision-Recall Curve")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "precision_recall_curve.png")
    plt.show()


if __name__ == "__main__":
    evaluate_model()
