import os
import torch
import joblib
import numpy as np
 
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
 
from common.model import CropRecommendationNN
 
 
def main():
 
    project_dir = os.path.dirname(os.path.abspath(__file__))
 
    model_path = os.path.join(
        project_dir, "results", "flower_global_model.pt"
    )
 
    data_dir = os.path.join(project_dir, "data")
    results_dir = os.path.join(project_dir, "results")
 
    os.makedirs(results_dir, exist_ok=True)
 
    device = torch.device("cpu")
 
    print("\nLoading test dataset...")
 
    X_test = joblib.load(os.path.join(data_dir, "X_test.pkl"))
    y_test = joblib.load(os.path.join(data_dir, "y_test.pkl"))
 
    label_encoder = joblib.load(
        os.path.join(data_dir, "label_encoder.pkl")
    )
 
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64)
 
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)
 
    print("Test features:", X_test_tensor.shape)
    print("Test labels:", y_test_tensor.shape)
 
    print("\nLoading federated global model...")
 
    model = CropRecommendationNN(
        input_size=26,
        num_classes=22
    )
 
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
 
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
 
    print("Global model loaded successfully!")
 
    print("\nGenerating predictions...")
 
    with torch.no_grad():
        outputs = model(X_test_tensor)
        predictions = torch.argmax(outputs, dim=1)
 
    y_true = y_test_tensor.numpy()
    y_pred = predictions.numpy()
 
    accuracy = accuracy_score(y_true, y_pred)
 
    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )
 
    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )
 
    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )
 
    print("\n" + "=" * 50)
    print("FEDERATED GLOBAL MODEL EVALUATION")
    print("=" * 50)
 
    print("Total test samples:", len(y_true))
    print("Correct predictions:", np.sum(y_true == y_pred))
    print("Incorrect predictions:", np.sum(y_true != y_pred))
 
    print("-" * 50)
 
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"Macro F1:  {f1 * 100:.2f}%")
 
    print("=" * 50)
 
    class_names = [str(name) for name in label_encoder.classes_]
 
    print("\nCLASSIFICATION REPORT")
    print("-" * 50)
 
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
 
    print(report)
 
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )
 
    confusion_matrix_path = os.path.join(
        results_dir, "confusion_matrix.csv"
    )
 
    np.savetxt(
        confusion_matrix_path,
        cm,
        delimiter=",",
        fmt="%d"
    )
 
    metrics_path = os.path.join(
        results_dir, "evaluation_metrics.txt"
    )
 
    with open(metrics_path, "w", encoding="utf-8") as file:
        file.write("FEDERATED GLOBAL MODEL EVALUATION\n")
        file.write("=" * 40 + "\n")
        file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Precision: {precision * 100:.2f}%\n")
        file.write(f"Recall: {recall * 100:.2f}%\n")
        file.write(f"Macro F1: {f1 * 100:.2f}%\n")
        file.write(f"Test samples: {len(y_true)}\n")
 
    print("\nConfusion matrix saved:", confusion_matrix_path)
    print("Evaluation metrics saved:", metrics_path)
    print("\nEvaluation completed successfully!")
 
 
if __name__ == "__main__":
    main()