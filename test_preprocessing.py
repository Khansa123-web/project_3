from src.preprocessing import load_and_preprocess_data

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    preprocessor
) = load_and_preprocess_data()

print("Training data shape:", X_train.shape)
print("Validation data shape:", X_val.shape)
print("Testing data shape:", X_test.shape)

print("\nTarget shapes:")
print("Training:", y_train.shape)
print("Validation:", y_val.shape)
print("Testing:", y_test.shape)

print("\nPreprocessing successful!")