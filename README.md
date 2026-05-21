# House Price Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.1-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.1-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.37.0-red)

## Overview

A machine learning application that predicts house prices using the Kaggle House Prices dataset. Built with XGBoost regression and deployed as an interactive Streamlit web application for real-time price estimation based on key property features.

## Demo

> [Screenshot of the Streamlit application interface]

## Project Structure

```
housepricepreditor/
├── data/
│   └── train.csv
├── models/
│   ├── .gitkeep
│   ├── house_price_model.joblib
│   └── feature_columns.joblib
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd housepricepreditor
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle:
   - Visit: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
   - Download `train.csv`
   - Place it in the `data/` directory

4. Train the model:
   ```bash
   python src/train.py
   ```

5. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Model

- **Algorithm**: XGBoost Regressor
- **Features used**:
  - GrLivArea (Above ground living area)
  - OverallQual (Overall material and finish quality)
  - GarageCars (Size of garage in car capacity)
  - TotalBsmtSF (Total square feet of basement area)
  - YearBuilt (Original construction date)
  - FullBath (Full bathrooms above grade)
  - Neighborhood (Physical locations within Ames city limits)
  - HouseStyle (Style of dwelling)

- **Preprocessing summary**:
  - Dropped columns with >40% missing values
  - Imputed numeric columns with median values
  - Imputed categorical columns with mode values
  - One-hot encoded all categorical features

## Results

| Metric | Score |
|--------|-------|
| R²     | _fill after training_ |
| RMSE   | _fill after training_ |
| MAE    | _fill after training_ |

## Tech Stack

Python · pandas · XGBoost · scikit-learn · Streamlit · joblib
