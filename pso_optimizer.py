import numpy as np
from physics_model import compute_physics_metrics


class ParticleSwarmOptimizer:
    """Particle Swarm Optimization for solar angle and voltage optimization."""

    def __init__(self, swarm_size: int = 18, iterations: int = 60, inertia: float = 0.72, c1: float = 1.45, c2: float = 1.45):
        self.swarm_size = swarm_size
        self.iterations = iterations
        self.inertia = inertia
        self.c1 = c1
        self.c2 = c2

    @staticmethod
    def objective_value(light_intensity, temperature, humidity, spectral_condition, angle, voltage):
        metrics = compute_physics_metrics(
            light_intensity=light_intensity,
            temperature=temperature,
            humidity=humidity,
            spectral_condition=spectral_condition,
            solar_angle=angle,
        )
        score = metrics["power"] * metrics["efficiency"]
        voltage_penalty = max(0.0, 0.5 - voltage) * 0.05
        return float(score - voltage_penalty)

    def optimize(self, sample: dict) -> dict:
        np.random.seed(42)
        positions = np.column_stack(
            [
                np.random.uniform(0, 90, size=self.swarm_size),
                np.random.uniform(0.28, 0.85, size=self.swarm_size),
            ]
        )
        velocities = np.zeros_like(positions)
        personal_best = positions.copy()
        personal_best_scores = np.full(self.swarm_size, -np.inf)

        global_best = None
        global_best_score = -np.inf
        convergence = []

        for iteration in range(self.iterations):
            for i in range(self.swarm_size):
                angle, voltage = positions[i]
                score = self.objective_value(
                    sample["light_intensity"],
                    sample["temperature"],
                    sample["humidity"],
                    sample["spectral_condition"],
                    angle,
                    voltage,
                )
                if score > personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best[i] = positions[i].copy()
                if score > global_best_score:
                    global_best_score = score
                    global_best = positions[i].copy()

            for i in range(self.swarm_size):
                r1, r2 = np.random.rand(), np.random.rand()
                velocities[i] = (
                    self.inertia * velocities[i]
                    + self.c1 * r1 * (personal_best[i] - positions[i])
                    + self.c2 * r2 * (global_best - positions[i])
                )
                positions[i] += velocities[i]
                positions[i, 0] = np.clip(positions[i, 0], 0.0, 90.0)
                positions[i, 1] = np.clip(positions[i, 1], 0.28, 0.85)

            convergence.append(global_best_score)

        optimized_metrics = compute_physics_metrics(
            light_intensity=sample["light_intensity"],
            temperature=sample["temperature"],
            humidity=sample["humidity"],
            spectral_condition=sample["spectral_condition"],
            solar_angle=float(global_best[0]),
        )

        return {
            "optimized_angle": float(global_best[0]),
            "optimized_voltage": float(np.clip(global_best[1], 0.28, 0.85)),
            "optimized_power": optimized_metrics["power"],
            "optimized_efficiency": optimized_metrics["efficiency"],
            "convergence_history": convergence,
        }

    def compare_passive_vs_optimized(self, sample: dict) -> dict:
        baseline_metrics = compute_physics_metrics(
            light_intensity=sample["light_intensity"],
            temperature=sample["temperature"],
            humidity=sample["humidity"],
            spectral_condition=sample["spectral_condition"],
            solar_angle=sample["solar_angle"],
        )
        optimized = self.optimize(sample)
        return {
            "baseline": {
                "angle": sample["solar_angle"],
                "voltage": baseline_metrics["voltage"],
                "power": baseline_metrics["power"],
                "efficiency": baseline_metrics["efficiency"],
            },
            "optimized": optimized,
        }
