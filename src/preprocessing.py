import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def load_and_preprocess_data(file_path="data/car_data.csv"):

    # 1. Load dataset
    df = pd.read_csv(file_path)

    # 2. Remove duplicate records
    df = df.drop_duplicates()

    # 3. Separate input features and target
    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]

    # 4. Identify numerical and categorical columns
    numerical_columns = ["Year", "KM_Driven"]

    categorical_columns = [
        "Brand",
        "Model",
        "Fuel",
        "Seller_Type",
        "Transmission",
        "Owner"
    ]

    # 5. Split data into training, validation and testing sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    # 6. Preprocessing numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
        ]
    )

    # 7. Fit only on training data to avoid data leakage
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor
    )