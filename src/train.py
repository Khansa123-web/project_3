import os
import random
import numpy as np
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import joblib
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_and_preprocess_data
from src.model import CarPriceModel


# 1. Set random seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# 2. Training function
def train_model(
    epochs=100,
    batch_size=32,
    learning_rate=0.001,
    dropout_rate=0.3,
    patience=10
):

    set_seed(42)

    # Create folders
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Load data
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        preprocessor
    ) = load_and_preprocess_data()

    # Scale target prices
    target_scaler = StandardScaler()

    y_train_scaled = target_scaler.fit_transform(
        y_train.values.reshape(-1, 1)
    )

    y_val_scaled = target_scaler.transform(
        y_val.values.reshape(-1, 1)
    )

    # Convert features into tensors
    X_train = torch.tensor(
        X_train.toarray(),
        dtype=torch.float32
    )

    X_val = torch.tensor(
        X_val.toarray(),
        dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train_scaled,
        dtype=torch.float32
    )

    y_val_tensor = torch.tensor(
        y_val_scaled,
        dtype=torch.float32
    )

    # Create DataLoaders
    train_dataset = TensorDataset(
        X_train, y_train_tensor
    )

    val_dataset = TensorDataset(
        X_val, y_val_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size
    )

    # Initialize model
    model = CarPriceModel(
        input_size=X_train.shape[1],
        hidden_size=128,
        dropout_rate=dropout_rate
    )

    # Loss and optimizer
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    # MLflow experiment
    mlflow.set_experiment(
        "Used Car Price Prediction"
    )

    with mlflow.start_run(
        run_name="Final PyTorch Model - Dropout 0.3"
    ):

        # Log parameters
        mlflow.log_params({
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "hidden_size": 128,
            "dropout_rate": dropout_rate,
            "patience": patience,
            "optimizer": "Adam",
            "loss_function": "MSELoss",
            "input_features": X_train.shape[1],
            "random_seed": 42
        })

        # Training loop
        for epoch in range(epochs):

            model.train()
            total_train_loss = 0.0

            for inputs, targets in train_loader:

                optimizer.zero_grad()

                predictions = model(inputs)

                loss = criterion(
                    predictions, targets
                )

                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

            train_loss = (
                total_train_loss / len(train_loader)
            )

            # Validation loop
            model.eval()
            total_val_loss = 0.0

            with torch.no_grad():

                for inputs, targets in val_loader:

                    predictions = model(inputs)

                    loss = criterion(
                        predictions, targets
                    )

                    total_val_loss += loss.item()

            val_loss = (
                total_val_loss / len(val_loader)
            )

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Log metrics
            mlflow.log_metric(
                "train_loss",
                train_loss,
                step=epoch + 1
            )

            mlflow.log_metric(
                "validation_loss",
                val_loss,
                step=epoch + 1
            )

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Validation Loss: {val_loss:.4f}"
            )

            # Save best model with verification
            if val_loss < best_val_loss:

                best_val_loss = val_loss
                epochs_without_improvement = 0

                model_path = "models/best_model.pth"

                torch.save(
                    model.state_dict(),
                    model_path
                )

                # Verify model file
                if not os.path.exists(model_path):
                    raise FileNotFoundError(
                        "Model file was not created!"
                    )

                file_size = os.path.getsize(model_path)

                if file_size == 0:
                    raise RuntimeError(
                        "Model file is empty!"
                    )

                print(
                    f"Best model saved. "
                    f"File size: {file_size} bytes"
                )

            else:
                epochs_without_improvement += 1

            # Early stopping
            if epochs_without_improvement >= patience:

                print(
                    f"\nEarly stopping triggered "
                    f"at epoch {epoch + 1}"
                )

                break

        # Final model file verification
        model_path = "models/best_model.pth"

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "Final model file is missing!"
            )

        if os.path.getsize(model_path) == 0:
            raise RuntimeError(
                "Final model file is empty!"
            )

        # Load best model weights
        model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        # Save preprocessing objects
        joblib.dump(
            preprocessor,
            "models/preprocessor.pkl"
        )

        joblib.dump(
            target_scaler,
            "models/target_scaler.pkl"
        )

        # Generate loss curve
        plt.figure(figsize=(8, 5))

        plt.plot(
            range(1, len(train_losses) + 1),
            train_losses,
            label="Training Loss"
        )

        plt.plot(
            range(1, len(val_losses) + 1),
            val_losses,
            label="Validation Loss"
        )

        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("Training and Validation Loss")

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            "reports/loss_curve.png"
        )

        plt.close()

        # Log best metrics
        mlflow.log_metric(
            "best_validation_loss",
            best_val_loss
        )

        mlflow.log_metric(
            "epochs_completed",
            len(train_losses)
        )

        # Log artifacts
        mlflow.log_artifact(
            "models/best_model.pth"
        )

        mlflow.log_artifact(
            "models/preprocessor.pkl"
        )

        mlflow.log_artifact(
            "models/target_scaler.pkl"
        )

        mlflow.log_artifact(
            "reports/loss_curve.png"
        )

        # Log final PyTorch model
        mlflow.pytorch.log_model(
            model,
            name="final_model",
            serialization_format="pickle"
        )

        print("\nTraining completed successfully!")

        print(
            "Best validation loss:",
            best_val_loss
        )

        print(
            "Epochs completed:",
            len(train_losses)
        )

        print(
            "Final model file size:",
            os.path.getsize(model_path),
            "bytes"
        )

        print("Model saved and verified successfully!")


if __name__ == "__main__":
    train_model()