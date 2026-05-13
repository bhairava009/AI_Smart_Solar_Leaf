import os
from pathlib import Path
import pandas as pd
from env_data_generator import SyntheticSolarDatasetGenerator
from cnn_classifier import SolarAIClassifier
from pso_optimizer import ParticleSwarmOptimizer
from visualizer import VisualizationService


class SolarSimulationEngine:
    """Pipeline orchestrator for dataset generation, model training, and optimization."""

    def __init__(self, root_dir: str = None):
        self.root_dir = Path(root_dir or Path(__file__).resolve().parents[0])
        self.dataset_path = self.root_dir / "dataset" / "solar_environment_dataset.csv"
        self.model_path = self.root_dir / "models" / "cnn_model.keras"
        self.output_dir = self.root_dir / "outputs"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_dataset(self):
        generator = SyntheticSolarDatasetGenerator(seed=2026)
        dataset = generator.generate_dataset(total_samples=6000, output_path=str(self.dataset_path))
        print(f"Dataset saved to {self.dataset_path}")
        return dataset

    def train_ai_model(self, dataset: pd.DataFrame):
        classifier = SolarAIClassifier(model_path=str(self.model_path))
        history, X_val, y_val_condition, y_val_angle, y_val_efficiency, y_val_power = classifier.train(dataset)
        print(f"Model training completed and saved to {self.model_path}")
        return classifier, history, X_val, y_val_condition

    def run_optimization(self, sample: dict):
        optimizer = ParticleSwarmOptimizer()
        comparison = optimizer.compare_passive_vs_optimized(sample)
        print("Optimization completed for one synthetic sample.")
        return comparison

    def create_visualizations(self, history, comparison):
        visualizer = VisualizationService(output_dir=str(self.output_dir))
        visualizer.plot_training_history(history)
        visualizer.plot_optimization_convergence(comparison["optimized"]["convergence_history"])
        visualizer.plot_efficiency_comparison(
            baseline=comparison["baseline"], optimized=comparison["optimized"]
        )
        print(f"Saved dashboard graphics in {self.output_dir}")

    def run(self):
        dataset = self.generate_dataset()
        classifier, history, _, _ = self.train_ai_model(dataset)
        sample_row = dataset.sample(n=1, random_state=42).iloc[0].to_dict()
        comparison = self.run_optimization(sample_row)
        self.create_visualizations(history, comparison)
        return {
            "dataset": dataset,
            "classifier": classifier,
            "sample": sample_row,
            "comparison": comparison,
        }


if __name__ == "__main__":
    engine = SolarSimulationEngine()
    engine.run()
