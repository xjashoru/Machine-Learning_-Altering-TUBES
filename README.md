# 🏠 House Price Prediction

A machine learning app that estimates house prices in Washington State, USA, based on 2014 sales data.

**[Try the live app on Streamlit](https://machine-learning-altering-tubes-2ihkcgm3ffgaikzusz98jn.streamlit.app/)**

> The app interface is in Indonesian. Predictions are in 2014 US dollars.

## Overview

You enter a house's location, size, rooms and condition, and the model returns an estimated sale price. The project compares a Linear Regression baseline with Random Forest and XGBoost regressors. The app uses the tuned XGBoost model.

## Dataset

`data.csv` contains 4,600 house sales from 2014. After removing 49 rows with a price of 0, 4,551 rows remain.

| Features | Description |
|----------|-------------|
| `bedrooms`, `bathrooms`, `floors` | Rooms and floors |
| `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement` | Sizes in square feet |
| `waterfront`, `view`, `condition` | Waterfront flag, view rating (0–4), condition (1–5) |
| `city`, `statezip` | Location |
| `house_age`, `is_renovated`, `yr_renovated` | Age and renovation history |

## Method

1. **Cleaning:** drop zero-price rows and the `date`, `country` and `street` columns.
2. **Feature engineering:** create `house_age` and `is_renovated`.
3. **Preprocessing:** scale numeric features and one-hot encode location inside a scikit-learn pipeline, which prevents data leakage.
4. **Target transform:** train on `log(price)` because prices are heavily right-skewed.
5. **Tuning and selection:** 80/20 train-test split, `RandomizedSearchCV`, and model selection by 5-fold cross-validation MAE.

## Results

Test set performance:

| Model | MAE (USD) | RMSE (USD) | R² | R² (log) | Median % error |
|-------|----------:|-----------:|---:|---------:|---------------:|
| Linear Regression | 121,959 | 722,116 | -2.505 | 0.747 | 11.34 |
| Random Forest | 109,305 | 222,100 | 0.668 | 0.723 | 12.09 |
| Random Forest (tuned) | 109,374 | 221,871 | 0.669 | 0.722 | 12.57 |
| XGBoost | 100,505 | 209,075 | 0.706 | 0.752 | 11.45 |
| **XGBoost (tuned)** | **98,058** | 220,029 | 0.675 | 0.759 | **10.82** |

Tuned XGBoost was chosen because it had the lowest cross-validation MAE (about $100,500). On the test set it also has the lowest MAE and median error, although untuned XGBoost scores better on RMSE and R².

## Getting started

Requires Python 3.11–3.13.

```bash
git clone https://github.com/xjashoru/Machine-Learning_-Altering-TUBES.git
cd Machine-Learning_-Altering-TUBES
pip install -r requirements.txt
streamlit run app.py
```

To rerun the training notebook, install the extra packages:

```bash
pip install jupyter matplotlib seaborn
jupyter notebook prediksi_harga_rumah.ipynb
```

Running the whole notebook overwrites `model_harga_rumah.joblib`.

## Project structure

```
├── app.py                        # Streamlit app
├── prediksi_harga_rumah.ipynb    # EDA, training and evaluation
├── data.csv                      # Dataset
├── model_harga_rumah.joblib      # Trained model
└── requirements.txt              # Dependencies
```

## Limitations

- The data covers Washington State in 2014 only, so estimates don't apply to other places or to current prices.
- The data contains extreme prices that look unusual for the house size, which strongly affects RMSE and R².
- Estimates are not official appraisals and can differ a lot from real prices.
