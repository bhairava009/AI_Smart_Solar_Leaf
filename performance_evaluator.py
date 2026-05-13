import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


class PerformanceEvaluator:
    """Evaluate model classification and regression performance."""

    @staticmethod
    def build_confusion_matrix(y_true, y_pred, labels):
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
        return matrix, report

    @staticmethod
    def regression_summary(y_true, y_pred):
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        return {"mse": float(mse), "mae": float(mae)}

    @staticmethod
    def format_report(report_text: str) -> str:
        return report_text.strip()
