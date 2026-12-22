"""
Ensemble forecasting pipeline.

Compares SARIMA, Prophet, XGBoost/LightGBM, and LSTM for predicting
weekly refuse tonnage by district.

Evaluation protocol: every model is fitted on the training period only and
forecasts the whole test period (TEST_WEEKS weeks) from a single forecast
origin. No model sees observed test-period values as inputs; the
autoregressive models (gradient boosting, LSTM) feed their own predictions
back in. The models are compared side by side; no combined (ensemble)
forecast is produced.

Usage:
    python -m src.analysis.prediction
"""

import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.analysis.evaluation import build_comparison_table, compute_prediction_metrics
from src.config import (
    DATA_PROCESSED,
    DEV_MODE,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    set_seeds,
    setup_logging,
)

logger = setup_logging("prediction")

TEST_WEEKS = 52  # last year as holdout
LOOKBACK = 52    # input sequence length for LSTM


# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------

def temporal_split(
    df: pd.DataFrame, group_col: str = "District_Code"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: everything before last TEST_WEEKS weeks is train."""
    max_date = df["week_start"].max()
    cutoff = max_date - pd.Timedelta(weeks=TEST_WEEKS)
    train = df[df["week_start"] <= cutoff].copy()
    test = df[df["week_start"] > cutoff].copy()

    # The models index weeks by position, so each series must be gap-free
    # (aggregate.py guarantees this).
    gaps = df.sort_values("week_start").groupby(group_col, observed=True)["week_start"].apply(
        lambda w: (w.diff().dropna() != pd.Timedelta(weeks=1)).sum()
    )
    if gaps.sum() > 0:
        raise ValueError(
            f"{int(gaps.sum())} gaps in weekly series; re-run src.processing.aggregate"
        )
    logger.info(f"Train: {train['week_start'].min()} to {train['week_start'].max()} ({len(train):,} rows)")
    logger.info(f"Test:  {test['week_start'].min()} to {test['week_start'].max()} ({len(test):,} rows)")
    return train, test


# ---------------------------------------------------------------------------
# Model 1: SARIMA (per district)
# ---------------------------------------------------------------------------

def run_sarima(train: pd.DataFrame, test: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Fit auto-ARIMA per district and forecast TEST_WEEKS ahead."""
    import pmdarima as pm

    logger.info("Running SARIMA forecasting...")
    predictions = []
    districts = train[group_col].unique()

    for district in tqdm(districts, desc="  SARIMA"):
        tr = train[train[group_col] == district].sort_values("week_start")
        te = test[test[group_col] == district].sort_values("week_start")

        if len(tr) < 104 or len(te) == 0:  # need at least 2 years
            continue

        y_train = tr["tons_refuse"].values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = pm.auto_arima(
                    y_train,
                    seasonal=True,
                    m=52,
                    max_p=3, max_q=3,
                    max_P=2, max_Q=2,
                    max_d=2, max_D=1,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action="ignore",
                    random_state=RANDOM_SEED,
                )
                fc = model.predict(n_periods=len(te))
            except Exception as e:
                logger.warning(f"  SARIMA failed for {district}: {e}")
                continue

        for i, (_, row) in enumerate(te.iterrows()):
            predictions.append({
                group_col: district,
                "week_start": row["week_start"],
                "y_true": row["tons_refuse"],
                "y_pred": fc[i] if i < len(fc) else np.nan,
                "model": "SARIMA",
            })

    return pd.DataFrame(predictions)


# ---------------------------------------------------------------------------
# Model 2: Prophet (per district)
# ---------------------------------------------------------------------------

def run_prophet(train: pd.DataFrame, test: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Fit Prophet per district."""
    from prophet import Prophet

    logger.info("Running Prophet forecasting...")
    predictions = []
    districts = train[group_col].unique()

    for district in tqdm(districts, desc="  Prophet"):
        tr = train[train[group_col] == district].sort_values("week_start")
        te = test[test[group_col] == district].sort_values("week_start")

        if len(tr) < 104 or len(te) == 0:
            continue

        prophet_df = tr[["week_start", "tons_refuse"]].rename(
            columns={"week_start": "ds", "tons_refuse": "y"}
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                )
                model.fit(prophet_df)
                future = pd.DataFrame({"ds": te["week_start"]})
                fc = model.predict(future)
            except Exception as e:
                logger.warning(f"  Prophet failed for {district}: {e}")
                continue

        for i, (_, row) in enumerate(te.iterrows()):
            predictions.append({
                group_col: district,
                "week_start": row["week_start"],
                "y_true": row["tons_refuse"],
                "y_pred": fc.iloc[i]["yhat"] if i < len(fc) else np.nan,
                "model": "Prophet",
            })

    return pd.DataFrame(predictions)


# ---------------------------------------------------------------------------
# Model 3: Gradient Boosting (global model, recursive multi-step forecast)
# ---------------------------------------------------------------------------

GB_LAGS = [1, 2, 4, 13, 26, 52]
GB_WINDOWS = [4, 13, 52]
GB_MIN_HISTORY = max(GB_LAGS)
GB_FEATURES = (
    [f"lag_{lag}" for lag in GB_LAGS]
    + [f"roll_{stat}_{w}" for w in GB_WINDOWS for stat in ("mean", "std")]
    + ["district_encoded", "year", "month", "week_of_year",
       "month_sin", "month_cos", "week_sin", "week_cos"]
)


def _gb_feature_row(history: np.ndarray, week: pd.Timestamp, district_idx: int) -> list[float]:
    """
    Features for predicting `week`, given the series up to the week before.

    This one function builds both the training rows and the forecast-time
    rows, so the two can never drift apart. During forecasting `history`
    holds observed training values followed by the model's own predictions.
    """
    feats = [history[-lag] for lag in GB_LAGS]
    for w in GB_WINDOWS:
        window = history[-w:]
        feats.append(window.mean())
        feats.append(window.std(ddof=1) if len(window) > 1 else 0.0)

    week = pd.Timestamp(week)
    month = week.month
    woy = int(week.isocalendar().week)
    feats += [
        district_idx, week.year, month, woy,
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
        np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52),
    ]
    return feats


def _gb_training_set(
    train: pd.DataFrame, group_col: str
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    """Training matrix from the training period only, plus per-district history."""
    districts = sorted(train[group_col].astype(str).unique())
    district_idx = {d: i for i, d in enumerate(districts)}

    rows, targets, histories = [], [], {}
    for district, grp in train.groupby(train[group_col].astype(str)):
        grp = grp.sort_values("week_start")
        y = grp["tons_refuse"].to_numpy(dtype=float)
        weeks = grp["week_start"].to_numpy()
        histories[district] = y
        for i in range(GB_MIN_HISTORY, len(y)):
            rows.append(_gb_feature_row(y[:i], weeks[i], district_idx[district]))
            targets.append(y[i])

    X = pd.DataFrame(rows, columns=GB_FEATURES, dtype=float)
    return X, np.asarray(targets, dtype=float), histories, district_idx


def _gb_recursive_forecast(
    model,
    histories: dict[str, np.ndarray],
    district_idx: dict[str, int],
    test: pd.DataFrame,
    group_col: str,
    model_name: str,
) -> pd.DataFrame:
    """
    Forecast every test week from the forecast origin, feeding each
    prediction back in as the lag input for later weeks. Observed test
    values are used only as y_true.
    """
    hist = {d: h.copy() for d, h in histories.items() if len(h) >= GB_MIN_HISTORY}
    test = test.assign(**{group_col: test[group_col].astype(str)})
    test = test[test[group_col].isin(hist)]

    predictions = []
    for week, week_rows in test.sort_values("week_start").groupby("week_start"):
        districts = week_rows[group_col].tolist()
        X = pd.DataFrame(
            [_gb_feature_row(hist[d], week, district_idx[d]) for d in districts],
            columns=GB_FEATURES, dtype=float,
        )
        y_pred = model.predict(X)
        for d, y_true, yp in zip(districts, week_rows["tons_refuse"].to_numpy(), y_pred):
            hist[d] = np.append(hist[d], yp)
            predictions.append({
                group_col: d,
                "week_start": week,
                "y_true": y_true,
                "y_pred": float(yp),
                "model": model_name,
            })

    return pd.DataFrame(predictions)


def run_gradient_boosting(
    train: pd.DataFrame, test: pd.DataFrame, group_col: str, save: bool = True
) -> pd.DataFrame:
    """Global XGBoost + LightGBM models across all districts."""
    import lightgbm as lgb
    import xgboost as xgb

    logger.info("Running Gradient Boosting forecasting (recursive multi-step)...")

    X_train, y_train, histories, district_idx = _gb_training_set(train, group_col)
    logger.info(f"  Training matrix: {X_train.shape}")

    logger.info("  Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)
    xgb_preds = _gb_recursive_forecast(
        xgb_model, histories, district_idx, test, group_col, "XGBoost"
    )

    logger.info("  Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(X_train, y_train)
    lgb_preds = _gb_recursive_forecast(
        lgb_model, histories, district_idx, test, group_col, "LightGBM"
    )

    if save:
        importance = pd.DataFrame({
            "feature": GB_FEATURES,
            "importance": xgb_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance.to_csv(RESULTS_DIR / "xgb_feature_importance.csv", index=False)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        xgb_model.save_model(str(MODELS_DIR / "xgb_model.json"))
        lgb_model.booster_.save_model(str(MODELS_DIR / "lgb_model.txt"))

    return pd.concat([xgb_preds, lgb_preds], ignore_index=True)


# ---------------------------------------------------------------------------
# Model 4: LSTM (PyTorch, recursive multi-step forecast)
# ---------------------------------------------------------------------------

LSTM_FEATURES = ["tons_refuse", "tons_paper", "tons_mgp"]  # refuse first


class WasteLSTM(nn.Module):
    """
    LSTM that maps the last LOOKBACK weeks of all streams to next week's
    value of every stream, so its output can be fed back in as input.
    """

    def __init__(self, n_features: int, hidden_dim: int = 64, n_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_dim, n_layers,
            batch_first=True, dropout=0.2,
        )
        self.fc = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def _get_device() -> torch.device:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_lstm_sequences(
    df: pd.DataFrame, group_col: str, lookback: int = LOOKBACK
) -> tuple[np.ndarray, np.ndarray]:
    """(lookback, n_features) input windows and next-week targets for all streams."""
    sequences, targets = [], []
    for _, grp in df.groupby(df[group_col].astype(str)):
        vals = grp.sort_values("week_start")[LSTM_FEATURES].to_numpy(dtype=float)
        for i in range(lookback, len(vals)):
            sequences.append(vals[i - lookback:i])
            targets.append(vals[i])
    n_feat = len(LSTM_FEATURES)
    return (
        np.asarray(sequences, dtype=float).reshape(-1, lookback, n_feat),
        np.asarray(targets, dtype=float).reshape(-1, n_feat),
    )


def run_lstm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    group_col: str,
    n_epochs: int = 50,
    save: bool = True,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """
    Train on windows that lie entirely in the training period, then forecast
    the test period recursively from the last training window. Observed test
    values are used only as y_true.
    """
    logger.info("Running LSTM forecasting (recursive multi-step)...")
    device = device or _get_device()
    logger.info(f"  Using device: {device}")

    X_train, Y_train = _build_lstm_sequences(train, group_col)
    if len(X_train) == 0:
        logger.warning("  Insufficient data for LSTM")
        return pd.DataFrame()

    # Normalize with training statistics (per stream)
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1)) + 1e-8
    X_train_norm = (X_train - mean) / std
    Y_train_norm = (Y_train - mean) / std

    train_ds = TensorDataset(
        torch.FloatTensor(X_train_norm),
        torch.FloatTensor(Y_train_norm),
    )
    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    torch.manual_seed(RANDOM_SEED)
    model = WasteLSTM(n_features=len(LSTM_FEATURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in tqdm(range(n_epochs), desc="  LSTM epochs"):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0 or epoch + 1 == n_epochs:
            logger.info(f"    Epoch {epoch+1}/{n_epochs}, loss={epoch_loss/len(train_loader):.4f}")

    # Forecast origin: the last LOOKBACK training weeks of each district
    test = test.assign(**{group_col: test[group_col].astype(str)})
    test_by_district = {
        d: g.sort_values("week_start") for d, g in test.groupby(group_col)
    }
    districts, windows = [], []
    for d, grp in train.groupby(train[group_col].astype(str)):
        if d in test_by_district and len(grp) >= LOOKBACK:
            vals = grp.sort_values("week_start")[LSTM_FEATURES].to_numpy(dtype=float)
            districts.append(d)
            windows.append((vals[-LOOKBACK:] - mean) / std)

    if not districts:
        logger.warning("  No district has both a full lookback window and test data")
        return pd.DataFrame()

    horizon = max(len(test_by_district[d]) for d in districts)
    window = torch.FloatTensor(np.stack(windows)).to(device)
    steps = []
    model.eval()
    with torch.no_grad():
        for _ in range(horizon):
            nxt = model(window)                       # (n_districts, n_features)
            steps.append(nxt.cpu().numpy())
            window = torch.cat([window[:, 1:, :], nxt.unsqueeze(1)], dim=1)

    # (n_districts, horizon) refuse forecasts in tons
    refuse = np.stack(steps, axis=1)[:, :, 0] * std[0] + mean[0]

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "features": LSTM_FEATURES,
                "lookback": LOOKBACK,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "n_epochs": n_epochs,
                "seed": RANDOM_SEED,
            },
            MODELS_DIR / "lstm_model.pt",
        )

    predictions = []
    for i, d in enumerate(districts):
        te = test_by_district[d]
        for step, (week, y_true) in enumerate(zip(te["week_start"], te["tons_refuse"])):
            predictions.append({
                group_col: d,
                "week_start": pd.Timestamp(week),
                "y_true": y_true,
                "y_pred": float(refuse[i, step]),
                "model": "LSTM",
            })

    return pd.DataFrame(predictions)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    set_seeds()
    logger.info("=" * 60)
    logger.info("Starting prediction pipeline")
    logger.info(f"Dev mode: {DEV_MODE}")
    logger.info(
        f"Protocol: {TEST_WEEKS}-week-ahead forecasts from a single origin; "
        "no test-period observations are used as model inputs"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    district_path = DATA_PROCESSED / "weekly_district.parquet"
    if not district_path.exists():
        logger.error(f"Data not found: {district_path}. Run aggregate.py first.")
        sys.exit(1)

    df = pd.read_parquet(district_path)
    logger.info(f"Loaded {len(df):,} rows, {df['District_Code'].nunique()} districts")

    # Split
    train, test = temporal_split(df)

    # Run all models
    all_predictions = []

    sarima_preds = run_sarima(train, test, "District_Code")
    all_predictions.append(sarima_preds)
    logger.info(f"SARIMA: {len(sarima_preds)} predictions")

    prophet_preds = run_prophet(train, test, "District_Code")
    all_predictions.append(prophet_preds)
    logger.info(f"Prophet: {len(prophet_preds)} predictions")

    gb_preds = run_gradient_boosting(train, test, "District_Code")
    all_predictions.append(gb_preds)
    logger.info(f"Gradient Boosting: {len(gb_preds)} predictions")

    lstm_preds = run_lstm(train, test, "District_Code")
    if len(lstm_preds) > 0:
        all_predictions.append(lstm_preds)
        logger.info(f"LSTM: {len(lstm_preds)} predictions")

    # Combine and evaluate
    results = pd.concat(all_predictions, ignore_index=True)
    results.to_parquet(RESULTS_DIR / "prediction_results.parquet", index=False)

    # Per-model metrics
    model_metrics = {}
    for model_name in results["model"].unique():
        subset = results[results["model"] == model_name]
        metrics = compute_prediction_metrics(
            subset["y_true"].values, subset["y_pred"].values
        )
        model_metrics[model_name] = metrics
        logger.info(f"\n{model_name}: {metrics}")

    comparison = build_comparison_table(model_metrics)
    comparison.to_csv(RESULTS_DIR / "prediction_comparison.csv")
    logger.info(f"\nModel comparison:\n{comparison.to_string()}")

    # Per-district metrics for the model with the lowest pooled test RMSE.
    # This is a description of the test results, not a model-selection
    # procedure: the test set is used to pick it.
    best_model = comparison["rmse"].idxmin()
    logger.info(f"\nLowest test RMSE: {best_model}")

    best_preds = results[results["model"] == best_model]
    district_metrics = []
    for district in best_preds["District_Code"].unique():
        subset = best_preds[best_preds["District_Code"] == district]
        m = compute_prediction_metrics(subset["y_true"].values, subset["y_pred"].values)
        m["District_Code"] = district
        district_metrics.append(m)

    district_df = pd.DataFrame(district_metrics)
    district_df.to_csv(RESULTS_DIR / "prediction_by_district.csv", index=False)

    logger.info("Prediction pipeline complete")


if __name__ == "__main__":
    main()
