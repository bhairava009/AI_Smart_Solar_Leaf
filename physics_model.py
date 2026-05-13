import numpy as np


def compute_spectral_modifier(spectral_condition: float) -> float:
    return np.clip(spectral_condition, 0.18, 1.0)


def compute_temperature_factor(temperature: float) -> float:
    return max(0.6, 1.0 - 0.004 * (temperature - 25.0))


def compute_humidity_factor(humidity: float) -> float:
    return max(0.65, 1.0 - 0.0015 * (humidity - 45.0))


def compute_effective_irradiance(
    light_intensity: float, spectral_condition: float, solar_angle: float
) -> float:
    angle_radians = np.radians(np.clip(solar_angle, 0.0, 90.0))
    intensity = light_intensity * compute_spectral_modifier(spectral_condition)
    return max(0.0, intensity * np.cos(angle_radians))


def compute_fill_factor(voltage: float, temperature: float) -> float:
    ff_base = 0.72 + 0.08 * np.tanh((voltage - 0.55) * 5.0)
    return float(np.clip(ff_base - 0.0015 * (temperature - 25.0), 0.55, 0.82))


def compute_voc(light_intensity: float, temperature: float) -> float:
    voltage = 0.62 + 0.00025 * light_intensity - 0.0021 * (temperature - 25.0)
    return float(np.clip(voltage, 0.35, 0.85))


def compute_isc(effective_irradiance: float) -> float:
    short_circuit_current = 0.0095 * effective_irradiance + 0.02
    return float(np.clip(short_circuit_current, 0.01, 9.8))


def compute_power_output(
    effective_irradiance: float, efficiency: float, area: float = 0.018
) -> float:
    return float(max(0.0, effective_irradiance / 1000.0 * area * 1000.0 * efficiency))


def compute_efficiency(
    light_intensity: float,
    spectral_condition: float,
    solar_angle: float,
    temperature: float,
    humidity: float,
) -> float:
    effective_irradiance = compute_effective_irradiance(
        light_intensity, spectral_condition, solar_angle
    )
    temperature_factor = compute_temperature_factor(temperature)
    humidity_factor = compute_humidity_factor(humidity)
    spectral_factor = compute_spectral_modifier(spectral_condition)
    base_efficiency = 0.21 * (effective_irradiance / 1000.0)
    efficiency = base_efficiency * temperature_factor * humidity_factor * spectral_factor
    return float(np.clip(efficiency, 0.02, 0.32))


def compute_physics_metrics(
    light_intensity: float,
    temperature: float,
    humidity: float,
    spectral_condition: float,
    solar_angle: float,
) -> dict:
    effective_irradiance = compute_effective_irradiance(
        light_intensity, spectral_condition, solar_angle
    )
    efficiency = compute_efficiency(
        light_intensity, spectral_condition, solar_angle, temperature, humidity
    )
    voltage = compute_voc(effective_irradiance, temperature)
    fill_factor = compute_fill_factor(voltage, temperature)
    current = compute_isc(effective_irradiance) * fill_factor
    power = compute_power_output(effective_irradiance, efficiency)

    return {
        "effective_irradiance": float(effective_irradiance),
        "voltage": float(np.clip(voltage, 0.2, 0.85)),
        "current": float(np.clip(current, 0.01, 9.9)),
        "power": float(np.clip(power, 0.0, 15.0)),
        "fill_factor": float(np.clip(fill_factor, 0.50, 0.82)),
        "efficiency": float(np.clip(efficiency, 0.02, 0.32)),
    }
