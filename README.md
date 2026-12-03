# House Price Prediction with ANN

Predict house sale prices from listing features using a feedforward
artificial neural network built with TensorFlow/Keras.

## Problem

Given a house listing — beds, baths, size, lot area, location and sale
status — estimate its sale price. Price is heavily skewed, so the model
learns the log-price instead of the raw dollar value.

## Dataset

US house listings (`data (1).csv`, included in this repo), sampled to
200,000 rows for training:

- Columns: `brokered_by`, `status`, `price`, `bed`, `bath`, `acre_lot`,
  `street`, `city`, `state`, `zip_code`, `house_size`, `prev_sold_date`
- Target: `price`, transformed with `log1p` before training

## Approach

1. **Cleaning** — missing values inspected per column (`house_size` and
   `prev_sold_date` have the most gaps); no duplicate rows.
2. **Target transform** — `y = log1p(price)` to handle the skewed price distribution.
3. **Scaling** — features and the log-price target standardised with
   `StandardScaler`.
4. **Split** — 80/20 train/test split (`random_state=42`).

## Model

A Keras `Sequential` network (11,905 trainable parameters):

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

Training converged with validation MAE around 0.45 on the scaled log-price.
The notebook's final evaluation step, however, compares the model's raw
(scaled log-price) predictions against log-prices without inverting the
target scaler first, so the dollar-scale figures it prints
(MAE ≈ $525,833, RMSE ≈ $1,281,847, R² ≈ −0.20) are not meaningful.

> **Known issue:** predictions must be inverse-transformed with the target
> scaler (`y_st`) before `expm1` to get real prices. Fixing that evaluation
> step is the next improvement for this repo.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook project1.ipynb
```

Run the cells top to bottom. Note: the notebook currently reads the dataset
from a local Windows path — point the `Dataset` variable at `data (1).csv`
in this repo before running.

## Files

- `project1.ipynb` — full pipeline: exploration, preprocessing, model, training, evaluation
- `data (1).csv` — house listings dataset (200,000-row sample used in the notebook)
- `requirements.txt` — Python dependencies
