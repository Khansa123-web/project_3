import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import numpy as np

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_and_preprocess_data
from src.model import CarPriceModel


def tune_hyperparameters():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        preprocessor
    ) = load_and_preprocess_data()

    target_scaler = StandardScaler()

    y_train_scaled = target_scaler.fit_transform(
        y_train.values.reshape(-1, 1)
    )

    y_val_scaled = target_scaler.transform(
        y_val.values.reshape(-1, 1)
    )

    X_train_tensor = torch.tensor(
        X_train.toarray(), dtype=torch.float32
    )

    X_val_tensor = torch.tensor(
        X_val.toarray(), dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train_scaled, dtype=torch.float32
    )

    y_val_tensor = torch.tensor(
        y_val_scaled, dtype=torch.float32
    )

    configurations = [
        {"learning_rate": 0.001, "batch_size": 32, "dropout_rate": 0.2},
        {"learning_rate": 0.001, "batch_size": 32, "dropout_rate": 0.3},
        {"learning_rate": 0.001, "batch_size": 64, "dropout_rate": 0.2},
        {"learning_rate": 0.001, "batch_size": 64, "dropout_rate": 0.3},
        {"learning_rate": 0.0005, "batch_size": 32, "dropout_rate": 0.2},
        {"learning_rate": 0.0005, "batch_size": 64, "dropout_rate": 0.3}
    ]

    mlflow.set_experiment("Used Car Price Prediction")

    best_loss = float("inf")
    best_config = None

    for config in configurations:

        train_dataset = TensorDataset(
            X_train_tensor, y_train_tensor
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True
        )

        model = CarPriceModel(
            input_size=X_train_tensor.shape[1],
            dropout_rate=config["dropout_rate"]
        )

        criterion = nn.MSELoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"]
        )

        with mlflow.start_run(
            run_name=f"Tuning_{config['learning_rate']}_{config['batch_size']}_{config['dropout_rate']}"
        ):

            mlflow.log_params(config)

            for epoch in range(50):

                model.train()
                total_loss = 0

                for inputs, targets in train_loader:

                    optimizer.zero_grad()

                    outputs = model(inputs)

                    loss = criterion(outputs, targets)

                    loss.backward()

                    optimizer.step()

                    total_loss += loss.item()

                train_loss = total_loss / len(train_loader)

                model.eval()

                with torch.no_grad():

                    val_predictions = model(X_val_tensor)

                    val_loss = criterion(
                        val_predictions,
                        y_val_tensor
                    ).item()

                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("validation_loss", val_loss, step=epoch)

            print(
                f"Config: {config} | Validation Loss: {val_loss:.4f}"
            )

            if val_loss < best_loss:

                best_loss = val_loss
                best_config = config.copy()

            mlflow.log_metric("best_validation_loss", val_loss)

    print("\nHyperparameter Tuning Completed!")
    print("Best Configuration:", best_config)
    print("Best Validation Loss:", best_loss)


if __name__ == "__main__":
    tune_hyperparameters()