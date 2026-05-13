import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import plotly.graph_objects as go


class VisualizationService:
    """Generate research-style charts and output files."""

    def __init__(self, output_dir: str = None):
        self.output_dir = Path(output_dir or Path(__file__).resolve().parents[0] / "outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_history(self, history):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.history["condition_output_accuracy"], label="Training Accuracy")
        ax.plot(history.history["val_condition_output_accuracy"], label="Validation Accuracy")
        ax.set_title("Model Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        fig_path = self.output_dir / "training_accuracy.png"
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

    def plot_optimization_convergence(self, convergence_history):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(len(convergence_history))),
                y=convergence_history,
                mode="lines+markers",
                name="Objective",
            )
        )
        fig.update_layout(
            title="PSO Convergence Curve",
            xaxis_title="Iteration",
            yaxis_title="Objective Score",
        )
        fig_path = self.output_dir / "optimization_convergence.html"
        fig.write_html(fig_path)
        return fig

    def plot_efficiency_comparison(self, baseline: dict, optimized: dict):
        labels = ["Baseline", "Optimized"]
        efficiency_values = [baseline["efficiency"], optimized["optimized_efficiency"]]
        power_values = [baseline["power"], optimized["optimized_power"]]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, efficiency_values, width, label="Efficiency")
        ax.bar(x + width / 2, power_values, width, label="Power (W)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title("Passive vs Optimized Photovoltaic Performance")
        ax.set_ylabel("Efficiency / Power")
        ax.legend()
        fig_path = self.output_dir / "efficiency_comparison.png"
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

    def plot_confusion_matrix(self, matrix, labels):
        fig, ax = plt.subplots(figsize=(7, 6))
        cax = ax.matshow(matrix, cmap="Blues")
        fig.colorbar(cax)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="left")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
        fig_path = self.output_dir / "confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)
        return fig

    def plot_power_output(self, baseline: dict, optimized: dict):
        labels = ["Baseline", "Optimized"]
        power_values = [baseline["power"], optimized["power"]]

        fig = go.Figure(data=[go.Bar(x=labels, y=power_values, marker_color=["#1f77b4", "#ff7f0e"])])
        fig.update_layout(
            title="Photovoltaic Power Output Comparison",
            xaxis_title="System Mode",
            yaxis_title="Power Output (W)",
        )
        fig_path = self.output_dir / "power_output_comparison.html"
        fig.write_html(fig_path)
        return fig
