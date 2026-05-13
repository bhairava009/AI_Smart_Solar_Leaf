import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


class SolarAIClassifier:
    """Deep learning classifier for environmental condition and solar prediction."""

    def __init__(self, model_path: str = None):
        self.model_path = model_path or str(Path(__file__).resolve().parents[0] / "models" / "cnn_model.keras")
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.model = None

    def build_model(self, num_classes: int):
        inputs = layers.Input(shape=(5, 1), name="solar_inputs")
        x = layers.Conv1D(32, kernel_size=2, activation="relu", padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Conv1D(64, kernel_size=2, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.22)(x)

        condition_output = layers.Dense(num_classes, activation="softmax", name="condition_output")(x)
        angle_output = layers.Dense(1, activation="linear", name="angle_output")(x)
        efficiency_output = layers.Dense(1, activation="linear", name="efficiency_output")(x)
        power_output = layers.Dense(1, activation="linear", name="power_output")(x)

        model = models.Model(
            inputs=inputs,
            outputs=[condition_output, angle_output, efficiency_output, power_output],
            name="solar_cnn_model",
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss={
                "condition_output": "sparse_categorical_crossentropy",
                "angle_output": "mse",
                "efficiency_output": "mse",
                "power_output": "mse",
            },
            metrics={"condition_output": "accuracy"},
        )
        self.model = model
        return model

    def prepare_data(self, dataset: pd.DataFrame):
        feature_columns = [
            "light_intensity",
            "temperature",
            "humidity",
            "spectral_condition",
            "solar_angle",
        ]
        X = dataset[feature_columns].values.astype(float)
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        X_scaled = X_scaled.reshape(-1, 5, 1)

        y_condition = self.label_encoder.fit_transform(dataset["environment_class"].values)
        y_angle = dataset["solar_angle"].values.astype(float)
        y_efficiency = dataset["photovoltaic_efficiency"].values.astype(float)
        y_power = dataset["estimated_power"].values.astype(float)

        return X_scaled, y_condition, y_angle, y_efficiency, y_power

    def train(self, dataset: pd.DataFrame, epochs: int = 30, batch_size: int = 64):
        X, y_condition, y_angle, y_efficiency, y_power = self.prepare_data(dataset)
        X_train, X_val, y_train_condition, y_val_condition, y_train_angle, y_val_angle, y_train_efficiency, y_val_efficiency, y_train_power, y_val_power = train_test_split(
            X,
            y_condition,
            y_angle,
            y_efficiency,
            y_power,
            test_size=0.18,
            random_state=42,
            stratify=y_condition,
        )

        model = self.build_model(num_classes=len(self.label_encoder.classes_))
        early_stop = callbacks.EarlyStopping(
            monitor="val_condition_output_accuracy",
            patience=6,
            restore_best_weights=True,
            mode="max",
        )
        history = model.fit(
            X_train,
            {
                "condition_output": y_train_condition,
                "angle_output": y_train_angle,
                "efficiency_output": y_train_efficiency,
                "power_output": y_train_power,
            },
            validation_data=(
                X_val,
                {
                    "condition_output": y_val_condition,
                    "angle_output": y_val_angle,
                    "efficiency_output": y_val_efficiency,
                    "power_output": y_val_power,
                },
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=2,
        )
        self.save_model()
        return history, X_val, y_val_condition, y_val_angle, y_val_efficiency, y_val_power

    @property
    def metadata_path(self) -> Path:
        return Path(self.model_path).parent / "cnn_metadata.pkl"

    def save_model(self):
        if self.model is None:
            raise RuntimeError("Model must be built before saving.")
        model_path = Path(self.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(model_path)
        self.save_metadata()

    def save_metadata(self):
        meta_path = self.metadata_path
        with open(meta_path, "wb") as handle:
            pickle.dump(
                {
                    "label_encoder": self.label_encoder,
                    "scaler": self.scaler,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Saved model not found: {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        self.load_metadata()
        return self.model

    def load_metadata(self):
        meta_path = self.metadata_path
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        with open(meta_path, "rb") as handle:
            meta = pickle.load(handle)
        self.label_encoder = meta["label_encoder"]
        self.scaler = meta["scaler"]

    def predict(self, feature_vector: np.ndarray):
        if self.model is None:
            self.load_model()
        prepared = self.scaler.transform(feature_vector.reshape(1, -1)).reshape(-1, 5, 1)
        results = self.model.predict(prepared, verbose=0)
        condition_index = int(np.argmax(results[0], axis=-1)[0])
        return {
            "environment_class": self.label_encoder.inverse_transform([condition_index])[0],
            "predicted_angle": float(results[1][0][0]),
            "predicted_efficiency": float(results[2][0][0]),
            "predicted_power": float(results[3][0][0]),
        }
