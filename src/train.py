"""Training script for House Price Predictor model."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error
from xgboost import XGBRegressor

from src.data_preprocessing import preprocess


def main() -> None:
    """Train the XGBoost model and save it to disk."""
    features_df, target_series, feature_column_names = preprocess(
        "data/kc_house_data.csv"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features_df,
        target_series,
        test_size=0.2,
        random_state=42,
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="rmse",
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print(f"✓ R²  : {r2:.4f}")
    print(f"✓ RMSE: {rmse:.2f}")

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    joblib.dump(model, models_dir / "house_price_model.joblib")
    joblib.dump(feature_column_names, models_dir / "feature_columns.joblib")

    print(f"\nModel saved to {models_dir / 'house_price_model.joblib'}")
    print(f"Feature columns saved to {models_dir / 'feature_columns.joblib'}")


if __name__ == "__main__":
    main()
