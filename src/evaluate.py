"""Evaluation script for House Price Predictor model."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

from src.data_preprocessing import preprocess


def main() -> None:
    """Evaluate the trained model and print evaluation report."""
    models_dir = Path("models")

    model = joblib.load(models_dir / "house_price_model.joblib")
    feature_columns = joblib.load(models_dir / "feature_columns.joblib")

    features_df, target_series, _ = preprocess("data/kc_house_data.csv")

    aligned_features = features_df.reindex(columns=feature_columns, fill_value=0)

    y_pred = model.predict(aligned_features)

    r2 = r2_score(target_series, y_pred)
    rmse = root_mean_squared_error(target_series, y_pred)
    mae = mean_absolute_error(target_series, y_pred)

    print("─── Model Evaluation Report ──────────────")
    print(f"R²   : {r2:.4f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"MAE  : {mae:.2f}")
    print("────────────────────────────────────────")
    print("Sample predictions (first 5 rows):")
    print("Actual     | Predicted  | Diff %")

    for i in range(min(5, len(target_series))):
        actual = target_series.iloc[i]
        predicted = y_pred[i]
        diff_pct = abs((predicted - actual) / actual) * 100 if actual != 0 else 0
        print(f"${actual:,.0f} | ${predicted:,.0f} | {diff_pct:.1f}%")


if __name__ == "__main__":
    main()
