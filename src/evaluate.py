import torch
import joblib
import json
import os

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import load_and_preprocess_data
from src.model import CarPriceModel


def evaluate_model():

    # 1. Load dataset
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        preprocessor
    ) = load_and_preprocess_data()

    # 2. Load saved preprocessing objects
    target_scaler = joblib.load("models/target_scaler.pkl")

    # 3. Convert test data into tensor
    X_test_tensor = torch.tensor(
        X_test.toarray(),
        dtype=torch.float32
    )

    # 4. Load trained model
    model = CarPriceModel(
        input_size=X_test.shape[1]
    )

    model.load_state_dict(
        torch.load(
            "models/best_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # 5. Make predictions
    with torch.no_grad():

        predictions_scaled = model(X_test_tensor).numpy()

    # 6. Convert scaled predictions back to original prices
    predictions = target_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    actual_prices = y_test.values

    # 7. Calculate evaluation metrics
    mae = mean_absolute_error(
        actual_prices,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(actual_prices, predictions)
    )

    r2 = r2_score(
        actual_prices,
        predictions
    )

    # 8. Display results
    print("\nModel Evaluation Results")
    print("------------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

    # 9. Save evaluation results
    os.makedirs("reports", exist_ok=True)

    results = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2_Score": float(r2)
    }

    with open(
        "reports/evaluation_results.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nEvaluation results saved successfully!")


if __name__ == "__main__":

    evaluate_model()