import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

#⏺️  Import logger
from modules.logger import log_event


def evaluate_system_from_logs(logs):
    #⏺️   LOG START OF EVALUATION
    log_event(f"Evaluation started with {len(logs)} logs")

    total = len(logs)
    correct = 0

    y_true = []
    y_pred = []

    for log in logs:
        actual = log.get("ground_truth")
        predicted = log.get("decision")

        if actual is None or predicted is None:
            continue

        y_true.append(1 if actual == "Human" else 0)
        y_pred.append(1 if predicted == "Human" else 0)

        if actual == predicted:
            correct += 1

    accuracy = correct / total if total > 0 else 0

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    #⏺️ FAR & FRR
    #⏺️ FAR = Bots classified as Human
    #⏺️ FRR = Humans classified as Bot

    bots = [i for i in range(len(y_true)) if y_true[i] == 0]
    humans = [i for i in range(len(y_true)) if y_true[i] == 1]

    FAR = sum(1 for i in bots if y_pred[i] == 1) / len(bots) if bots else 0
    FRR = sum(1 for i in humans if y_pred[i] == 0) / len(humans) if humans else 0

    #⏺️  UPDATED RETURN BLOCK
    results = {
        "total_samples": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "FAR": FAR,
        "FRR": FRR,
        "confusion_matrix": cm.tolist()
    }

    #⏺️  LOG RESULTS
    log_event(f"Evaluation results: {results}")

    return results


#⏺️ ---------------- OPTIONAL: CSV EVALUATION ----------------
def evaluate_from_csv(file_path="data/human_dataset.csv"):
    df = pd.read_csv(file_path)

    y_true = df["label"].map({"Human": 1, "Bot": 0})
    y_pred = df["prediction"].map({"Human": 1, "Bot": 0})

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    FAR = sum((y_true == 0) & (y_pred == 1)) / sum(y_true == 0)
    FRR = sum((y_true == 1) & (y_pred == 0)) / sum(y_true == 1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "FAR": FAR,
        "FRR": FRR,
        "confusion_matrix": cm.tolist()
    }
