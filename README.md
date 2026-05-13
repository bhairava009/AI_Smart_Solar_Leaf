# AI-Optimized Smart Solar Leaf System

A research-grade Python platform for synthetic photovoltaic simulation, AI prediction, and optimization inspired by biohybrid solar leaves.

## Project Overview

This project demonstrates a software-only photovoltaic optimization system that:
- Generates synthetic solar environment datasets
- Trains a deep learning model for environmental classification and solar output prediction
- Applies Particle Swarm Optimization (PSO) to maximize solar efficiency
- Simulates photovoltaic physics for voltage, current, power, and efficiency
- Displays performance through a Streamlit dashboard

## Folder Structure

```
AI_Smart_Solar_Leaf/
├── dataset/
├── models/
├── outputs/
├── dashboard/
│   └── app.py
├── env_data_generator.py
├── cnn_classifier.py
├── pso_optimizer.py
├── physics_model.py
├── simulation_engine.py
├── performance_evaluator.py
├── visualizer.py
├── requirements.txt
└── README.md
```

## Setup Instructions

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate the synthetic dataset and train the AI model:

```bash
python simulation_engine.py
```

4. Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## Key Features

- `dataset/solar_environment_dataset.csv`: 6000 synthetic samples covering 5 environmental classes
- `models/cnn_model.h5`: trained TensorFlow CNN model
- `simulation_engine.py`: full training and optimization pipeline
- `dashboard/app.py`: interactive Streamlit dashboard
- `outputs/`: saved plots, convergence charts, and performance graphics

## Notes for Reviewers

- The system uses simulated environmental conditions rather than real sensor inputs.
- The AI model performs multi-task learning: classification plus regression for angle, efficiency, and power.
- PSO is used to explore angle/voltage adaptation and compare passive vs optimized performance.
- Visualizations leverage both Plotly and Matplotlib for polished presentation.

## Recommended Use Cases

- Capstone project showcase
- Renewable energy portfolio demo
- Research proof-of-concept for intelligent solar optimization
- Prototype for energy systems internship interviews
