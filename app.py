"""Streamlit app for House Price Predictor."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model_and_columns():
    """Load the trained model and feature columns."""
    models_dir = Path("models")
    model = joblib.load(models_dir / "house_price_model.joblib")
    feature_columns = joblib.load(models_dir / "feature_columns.joblib")
    return model, feature_columns


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(
        page_title="House Price Predictor",
        layout="wide",
        page_icon="🏠",
    )

    models_dir = Path("models")
    if not (models_dir / "house_price_model.joblib").exists() or not (
        models_dir / "feature_columns.joblib"
    ).exists():
        st.warning(
            "Model files not found. Please run `python src/train.py` first."
        )
        st.stop()

    model, feature_columns = load_model_and_columns()

    st.sidebar.header("Input Features")

    gr_liv_area = st.sidebar.slider(
        "Above Ground Living Area (sq ft)",
        min_value=500,
        max_value=5000,
        step=50,
        value=1500,
    )

    overall_qual = st.sidebar.slider(
        "Overall Quality (1-10)",
        min_value=1,
        max_value=10,
        step=1,
        value=5,
    )

    garage_cars = st.sidebar.slider(
        "Garage Car Capacity",
        min_value=0,
        max_value=4,
        step=1,
        value=2,
    )

    total_bsmt_sf = st.sidebar.slider(
        "Total Basement Area (sq ft)",
        min_value=0,
        max_value=3000,
        step=50,
        value=800,
    )

    year_built = st.sidebar.slider(
        "Year Built",
        min_value=1900,
        max_value=2024,
        step=1,
        value=2000,
    )

    full_bath = st.sidebar.slider(
        "Full Bathrooms",
        min_value=0,
        max_value=4,
        step=1,
        value=2,
    )

    neighborhood = st.sidebar.selectbox(
        "Neighborhood",
        options=[
            "NAmes",
            "CollgCr",
            "OldTown",
            "Edwards",
            "Somerst",
            "NridgHt",
            "Gilbert",
            "Sawyer",
            "NWAmes",
            "SawyerW",
        ],
    )

    house_style = st.sidebar.selectbox(
        "House Style",
        options=[
            "1Story",
            "2Story",
            "1.5Fin",
            "SLvl",
            "SFoyer",
            "2.5Unf",
        ],
    )

    st.title("House Price Predictor")
    st.markdown(
        "Predict house prices based on key features using an XGBoost model."
    )

    if st.button("Predict Price"):
        input_data = {
            "GrLivArea": gr_liv_area,
            "OverallQual": overall_qual,
            "GarageCars": garage_cars,
            "TotalBsmtSF": total_bsmt_sf,
            "YearBuilt": year_built,
            "FullBath": full_bath,
            "Neighborhood": neighborhood,
            "HouseStyle": house_style,
        }

        input_df = pd.DataFrame([input_data])

        input_encoded = pd.get_dummies(input_df, drop_first=True, dtype=int)

        input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)

        prediction = model.predict(input_aligned)[0]

        st.metric(label="Estimated Price", value=f"${prediction:,.0f}")

        st.markdown("---")
        st.caption(
            "Note: This prediction is based on the trained model and may not "
            "reflect actual market conditions. Use for reference only."
        )

        st.info(
            """
            **Model Performance Summary:**
            - Algorithm: XGBoost Regressor
            - Training Data: Kaggle House Prices dataset
            - Features: 8 key features including living area, quality, and location
            """
        )


if __name__ == "__main__":
    main()
