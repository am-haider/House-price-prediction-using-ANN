# House Price Prediction with ANN

Predict house sale prices from property features using a feedforward
artificial neural network built with TensorFlow/Keras.

## Problem

Given a house — bedrooms, bathrooms, living area, lot size, condition,
location and more — estimate its sale price. Price is heavily skewed, so
the model learns the log-price instead of the raw dollar value.

## Dataset

`data (1).csv`, included in this repo: 4,600 house sales with 18 columns
and no missing values.

- Columns: `date`, `price`, `bedrooms`, `bathrooms`, `sqft_living`,
  `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `sqft_above`,
  `sqft_basement`, `yr_built`, `yr_renovated`, `street`, `city`,
  `statezip`, `country`
- Target: `price`, transformed with `log1p` before training
- Features used (14): `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`,
  `floors`, `waterfront`, `view`, `condition`, `sqft_above`,
  `sqft_basement`, `yr_built`, `yr_renovated`, `city`, `statezip`
- Dropped before training: `date`, `street` (almost every row is unique)
  and `country` (the same value, USA, in every row)

## Approach

1. **Cleaning** — missing values checked per column (none in this dataset)
   and filled with the column mean/mode if any appear.
2. **Encoding** — `city` (44 unique values) and `statezip` (77 unique
   values) label-encoded.
3. **Target transform** — `y = log1p(price)` to handle the skewed price
   distribution.
4. **Scaling** — features and the log-price target standardised with
   `StandardScaler`.
5. **Split** — 80/20 train/test split (`random_state=42`).

## Model

A Keras `Sequential` network (12,289 trainable parameters):

| Layer | Units | Activation |
| ----- | ----- | ---------- |
| Dense | 128 | ReLU |
| Dense | 64 | ReLU |
| Dense | 32 | ReLU |
| Dense | 1 | Linear |

- Loss: mean squared error
- Optimiser: Adam (learning rate 0.01)
- Metric: MAE
- Training: up to 100 epochs, batch size 32, early stopping on `val_loss`
  (patience 5, best weights restored)

## Results

Test set (20% split, `random_state=42`), with the dataset used exactly as
included in this repo:

| Metric | Value |
| ------ | ----- |
| MAE | about $221,209 |
| RMSE | about $1,004,805 |
| R² | about 0.01 |

These figures are from one run of the same 128-64-32 model and training
settings as `project1.ipynb`, replicated outside TensorFlow, so they are
approximate and will vary slightly between runs. The dataset is reported
as-is: it includes 49 rows with a price of 0 and one house priced at
$26,590,000, which strongly affects RMSE and R².

The final evaluation converts predictions back to dollars — inverse
transform with the target scaler (`y_st`) first, then `expm1` — before
computing these metrics against the actual prices.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook project1.ipynb
```

Run the cells top to bottom. The notebook loads `data (1).csv` from this
repo, so no path changes are needed.

## Files

- `project1.ipynb` — full pipeline: exploration, preprocessing, model, training, evaluation
- `data (1).csv` — house sales dataset (4,600 rows)
- `requirements.txt` — Python dependencies
