import numpy as np
import pandas as pd
from pathlib import Path
from physics_model import compute_physics_metrics


class SyntheticSolarDatasetGenerator:
    """Generate synthetic solar environmental data for training and testing."""

    ENVIRONMENT_CLASSES = [
        "Direct Sunlight",
        "Cloudy Weather",
        "Partial Shade",
        "Indoor LED",
        "Indoor Fluorescent",
    ]

    CLASS_PROFILES = {
        "Direct Sunlight": {
            "intensity": (850, 1200),
            "temperature": (20, 45),
            "humidity": (10, 40),
            "spectral": (0.85, 1.0),
            "angle": (20, 70),
        },
        "Cloudy Weather": {
            "intensity": (300, 700),
            "temperature": (10, 30),
            "humidity": (40, 90),
            "spectral": (0.55, 0.85),
            "angle": (30, 80),
        },
        "Partial Shade": {
            "intensity": (150, 500),
            "temperature": (15, 35),
            "humidity": (30, 70),
            "spectral": (0.45, 0.75),
            "angle": (10, 70),
        },
        "Indoor LED": {
            "intensity": (10, 150),
            "temperature": (18, 28),
            "humidity": (20, 55),
            "spectral": (0.20, 0.45),
            "angle": (0, 45),
        },
        "Indoor Fluorescent": {
            "intensity": (20, 220),
            "temperature": (18, 30),
            "humidity": (25, 65),
            "spectral": (0.25, 0.55),
            "angle": (0, 60),
        },
    }

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def _sample_one(self, category: str) -> dict:
        profile = self.CLASS_PROFILES[category]
        light_intensity = float(self.rng.uniform(*profile["intensity"]))
        temperature = float(self.rng.uniform(*profile["temperature"]))
        humidity = float(self.rng.uniform(*profile["humidity"]))
        spectral_condition = float(self.rng.uniform(*profile["spectral"]))
        solar_angle = float(self.rng.uniform(*profile["angle"]))

        physics_metrics = compute_physics_metrics(
            light_intensity=light_intensity,
            temperature=temperature,
            humidity=humidity,
            spectral_condition=spectral_condition,
            solar_angle=solar_angle,
        )

        row = {
            "environment_class": category,
            "light_intensity": round(light_intensity, 2),
            "temperature": round(temperature, 2),
            "humidity": round(humidity, 2),
            "spectral_condition": round(spectral_condition, 3),
            "solar_angle": round(solar_angle, 2),
            "estimated_voltage": round(physics_metrics["voltage"], 3),
            "estimated_current": round(physics_metrics["current"], 3),
            "estimated_power": round(physics_metrics["power"], 3),
            "photovoltaic_efficiency": round(physics_metrics["efficiency"], 4),
        }
        return row

    def generate_dataset(self, total_samples: int, output_path: str) -> pd.DataFrame:
        records = []
        class_count = len(self.ENVIRONMENT_CLASSES)
        base = total_samples // class_count
        remainder = total_samples % class_count

        for i, category in enumerate(self.ENVIRONMENT_CLASSES):
            samples = base + (1 if i < remainder else 0)
            for _ in range(samples):
                records.append(self._sample_one(category))

        dataset = pd.DataFrame(records)
        dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(output_file, index=False)

        train_df = dataset.iloc[:5000].reset_index(drop=True)
        test_df = dataset.iloc[5000:6000].reset_index(drop=True)
        train_df.to_csv(output_file.parent / "train_dataset.csv", index=False)
        test_df.to_csv(output_file.parent / "test_dataset.csv", index=False)
        return dataset


if __name__ == "__main__":
    generator = SyntheticSolarDatasetGenerator(seed=2026)
    generator.generate_dataset(
        total_samples=6000,
        output_path=Path(__file__).resolve().parents[0] / "dataset" / "solar_environment_dataset.csv",
    )
    print("Dataset generated at dataset/solar_environment_dataset.csv")
