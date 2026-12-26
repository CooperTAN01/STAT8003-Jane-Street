# Lecturer's Original Gating Reply

This file preserves the lecturer's provided implementation and advice. The
review and Jane Street-specific interpretation are in
[LECTURER_GATING_GUIDANCE.md](LECTURER_GATING_GUIDANCE.md).

> Below is a complete PyTorch + statsmodels implementation of a Gated Hybrid
> (Mixture of Experts) forecasting model with a strictly out-of-sample
> walk-forward backtest loop.
>
> To prevent look-ahead bias, the code separates the training into two stages
> inside the rolling window:
>
> - **Out-of-Fold Expert Generation:** The ARIMA and LSTM models generate
>   strictly out-of-sample predictions across the training window.
> - **Gating Network Optimization:** The PyTorch Gating Network trains only on
>   those out-of-sample expert forecasts alongside stationary regime features
>   (rolling volatility, momentum, and trailing expert error ratios), using an
>   entropy penalty to prevent gate collapse.
>
> ## Python Implementation (ARIMA + LSTM + Gating Network)

```python
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)


# ==========================================
# 1. PyTorch Models: LSTM Expert & Gating Net
# ==========================================
class LSTMExpert(nn.Module):

  def __init__(self, input_dim=1, hidden_dim=32, num_layers=1):
    super().__init__()
    self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
    self.fc = nn.Linear(hidden_dim, 1)

  def forward(self, x):
    # x shape: (batch, seq_len, input_dim)
    out, _ = self.lstm(x)
    return self.fc(out[:, -1, :])


class GatingNetwork(nn.Module):

  def __init__(self, regime_dim, hidden_dim=16):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(regime_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden_dim, 2),  # Outputs logits for [ARIMA_weight, LSTM_weight]
        nn.Softmax(dim=-1),
    )

  def forward(self, regime_features):
    return self.net(regime_features)


# ==========================================
# 2. Helper Functions for Data & Training
# ==========================================
def create_sequences(data, seq_len):
  xs, ys = [], []
  for i in range(len(data) - seq_len):
    xs.append(data[i : i + seq_len])
    ys.append(data[i + seq_len])
  return np.array(xs), np.array(ys)


def build_regime_features(returns, arima_preds, lstm_preds):
  """Creates stationary market state features for the gating network."""
  df = pd.DataFrame({
      "ret": returns,
      "arima_err": np.abs(returns - arima_preds),
      "lstm_err": np.abs(returns - lstm_preds),
  })
  # Feature 1: Short-term vs. Long-term Volatility Ratio (Regime shift detector)
  df["vol_ratio"] = df["ret"].rolling(5).std() / (
      df["ret"].rolling(20).std() + 1e-8
  )
  # Feature 2: 5-day Momentum (Absolute return magnitude)
  df["momentum_5d"] = df["ret"].rolling(5).mean().abs()
  # Feature 3: Trailing 10-day Relative Error (Which expert is currently winning?)
  df["err_diff"] = (
      df["arima_err"].rolling(10).mean() - df["lstm_err"].rolling(10).mean()
  )

  # Shift by 1 so features at index t only use data available up to t-1
  features = df[["vol_ratio", "momentum_5d", "err_diff"]].shift(1).bfill()
  return features.values


def train_lstm(X_train, y_train, epochs=25, lr=0.005):
  model = LSTMExpert(input_dim=1, hidden_dim=32)
  optimizer = optim.Adam(model.parameters(), lr=lr)
  criterion = nn.MSELoss()

  X_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
  y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)

  model.train()
  for _ in range(epochs):
    optimizer.zero_grad()
    preds = model(X_t)
    loss = criterion(preds, y_t)
    loss.backward()
    optimizer.step()
  return model


def train_gating_network(
    regime_X, arima_p, lstm_p, y_true, epochs=60, lr=0.01, entropy_reg=0.01
):
  """Trains the gating network using MSE + Entropy Regularization to prevent gate collapse."""
  gate = GatingNetwork(regime_dim=regime_X.shape[1])
  optimizer = optim.Adam(gate.parameters(), lr=lr)

  R_t = torch.tensor(regime_X, dtype=torch.float32)
  A_t = torch.tensor(arima_p, dtype=torch.float32)
  L_t = torch.tensor(lstm_p, dtype=torch.float32)
  Y_t = torch.tensor(y_true, dtype=torch.float32)

  gate.train()
  for _ in range(epochs):
    optimizer.zero_grad()
    weights = gate(R_t)  # Shape: (N, 2)
    w_arima, w_lstm = weights[:, 0], weights[:, 1]

    # Combined weighted forecast
    y_hat = w_arima * A_t + w_lstm * L_t
    mse_loss = torch.mean((Y_t - y_hat) ** 2)

    # Entropy penalty encourages non-degenerate weights (avoids 100% / 0% collapse)
    entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()
    loss = mse_loss - entropy_reg * entropy

    loss.backward()
    optimizer.step()
  return gate


# ==========================================
# 3. Walk-Forward Backtest Engine
# ==========================================
def walk_forward_gated_backtest(
    returns, train_window=200, seq_len=15, refit_every=10
):
  """Executes a strictly out-of-sample walk-forward backtest."""
  n = len(returns)
  results = []

  # Pre-compute rolling 1-step ARIMA forecasts to avoid redundant fitting
  arima_oos = np.zeros(n)
  for t in range(seq_len, n):
    if t % refit_every == 0 or t == seq_len:
      # Fit ARIMA(1,0,1) on trailing window
      hist = returns[max(0, t - train_window) : t]
      try:
        arima_fit = ARIMA(hist, order=(1, 0, 1)).fit()
        arima_oos[t] = arima_fit.forecast(steps=1)[0]
      except Exception:
        arima_oos[t] = np.mean(hist)
    else:
      arima_oos[t] = arima_oos[t - 1]

  # Walk-forward loop over test period
  lstm_model, gate_model, scaler = None, None, None
  lstm_oos = np.zeros(n)

  for t in range(train_window, n):
    # Re-train LSTM and Gating Network every `refit_every` steps
    if (t - train_window) % refit_every == 0:
      train_slice = returns[t - train_window : t]
      X_seq, y_seq = create_sequences(train_slice, seq_len)

      # Train LSTM Expert
      lstm_model = train_lstm(X_seq, y_seq, epochs=30)

      # Generate in-window LSTM predictions (for gate training)
      lstm_model.eval()
      with torch.no_grad():
        lstm_in_preds = (
            lstm_model(torch.tensor(X_seq, dtype=torch.float32).unsqueeze(-1))
            .squeeze()
            .numpy()
        )

      # Align indices inside the training window
      aligned_y = y_seq
      aligned_arima = arima_oos[t - train_window + seq_len : t]

      # Build & scale regime features for the training window
      raw_regime = build_regime_features(
          aligned_y, aligned_arima, lstm_in_preds
      )
      scaler = StandardScaler()
      scaled_regime = scaler.fit_transform(raw_regime)

      # Train Gating Network
      gate_model = train_gating_network(
          scaled_regime, aligned_arima, lstm_in_preds, aligned_y
      )

    # --- Predict Step t (Strictly Out-of-Sample) ---
    current_seq = (
        torch.tensor(returns[t - seq_len : t], dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(-1)
    )
    lstm_model.eval()
    with torch.no_grad():
      pred_lstm = lstm_model(current_seq).item()
    lstm_oos[t] = pred_lstm
    pred_arima = arima_oos[t]

    # Build current state regime features using data up to t-1
    hist_y = returns[t - 25 : t]
    hist_a = arima_oos[t - 25 : t]
    hist_l = lstm_oos[t - 25 : t]
    curr_regime_raw = build_regime_features(hist_y, hist_a, hist_l)[-1:]
    curr_regime_scaled = scaler.transform(curr_regime_raw)

    gate_model.eval()
    with torch.no_grad():
      w = gate_model(
          torch.tensor(curr_regime_scaled, dtype=torch.float32)
      ).squeeze()
      w_arima, w_lstm = w[0].item(), w[1].item()

    gated_forecast = w_arima * pred_arima + w_lstm * pred_lstm

    results.append({
        "t": t,
        "actual": returns[t],
        "arima_pred": pred_arima,
        "lstm_pred": pred_lstm,
        "gated_pred": gated_forecast,
        "w_arima": w_arima,
        "w_lstm": w_lstm,
    })

  return pd.DataFrame(results)


# ==========================================
# 4. Run Synthetic Regime-Switching Test
# ==========================================
if __name__ == "__main__":
  # Generate 450 days of regime-switching returns:
  # Regime A (Days 0-250): Calm AR(1) mean-reverting market
  # Regime B (Days 250-450): High-volatility non-linear momentum market
  n_days = 450
  r = np.zeros(n_days)
  for i in range(1, n_days):
    if i < 250:
      r[i] = -0.35 * r[i - 1] + np.random.normal(0, 0.008)
    else:
      r[i] = 0.45 * np.tanh(r[i - 1] * 25) * 0.02 + np.random.normal(0, 0.022)

  df_res = walk_forward_gated_backtest(
      r, train_window=200, seq_len=15, refit_every=10
  )

  # Evaluate RMSE and Directional Trading Performance (Sign Strategy)
  for col in ["arima_pred", "lstm_pred", "gated_pred"]:
    rmse = np.sqrt(np.mean((df_res["actual"] - df_res[col]) ** 2))
    strat_ret = np.sign(df_res[col]) * df_res["actual"]
    sharpe = (strat_ret.mean() / (strat_ret.std() + 1e-8)) * np.sqrt(252)
    print(f"{col:12s} | RMSE: {rmse:.5f} | Annualized Sharpe: {sharpe:.2f}")

  print(
      "\nAverage Gate Weights in Calm Regime (t < 250):  ARIMA ="
      f" {df_res[df_res['t'] < 250]['w_arima'].mean():.2f}, LSTM ="
      f" {df_res[df_res['t'] < 250]['w_lstm'].mean():.2f}"
  )
  print(
      "Average Gate Weights in Volatile Regime (t >= 250): ARIMA ="
      f" {df_res[df_res['t'] >= 250]['w_arima'].mean():.2f}, LSTM ="
      f" {df_res[df_res['t'] >= 250]['w_lstm'].mean():.2f}"
  )
```

## Key Design Choices in This Script

- **Target stationarity:** It uses returns rather than raw prices. The reply
  warns that non-stationary price levels can shift across walk-forward windows.
- **Entropy regularization (`entropy_reg=0.01`):** Subtracting Shannon entropy
  from MSE encourages the gate away from `[1.0, 0.0]`-style collapse.
- **Computational efficiency (`refit_every=10`):** It steps forward daily while
  re-optimizing the recurrent and gating models periodically.

## Upgrading for Production Research

The reply warns that in-window LSTM forecasts can be overfit and recommends
replacing `lstm_in_preds` with nested expanding-window OOF forecasts (or purged
folds) before fitting the gate.

## Replacing the Expert

The lecturer says the LSTM can be replaced by a GRU or Transformer without
changing the gating architecture. The gate consumes scalar expert forecasts
and trailing forecast errors, so the deep-learning expert is modular.

### GRU Expert (recommended in the reply for daily data)

```python
class GRUExpert(nn.Module):

  def __init__(self, input_dim=1, hidden_dim=32, num_layers=1):
    super().__init__()
    self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
    self.fc = nn.Linear(hidden_dim, 1)

  def forward(self, x):
    # x shape: (batch, seq_len, input_dim)
    out, _ = self.gru(x)
    return self.fc(out[:, -1, :])
```

### Lightweight Time-Series Transformer Expert

The reply suggests positional embeddings and a compact encoder for a
Transformer replacement:

```python
class TransformerExpert(nn.Module):

  def __init__(
      self, input_dim=1, d_model=32, nhead=4, num_layers=1, seq_len=15
  ):
    super().__init__()
    self.input_proj = nn.Linear(input_dim, d_model)
    self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=d_model * 2,
        dropout=0.2,
        batch_first=True,
    )
    self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    self.fc = nn.Linear(d_model, 1)

  def forward(self, x):
    # x shape: (batch, seq_len, input_dim)
    x = self.input_proj(x) + self.pos_embedding[:, : x.size(1), :]
    out = self.encoder(x)
    return self.fc(out[:, -1, :])
```

## Practical Architecture Advice from the Reply

- Choose GRU for daily/weekly walk-forward experiments with smaller rolling
  windows; the reply cites fewer parameters and faster refits.
- Consider a Transformer for longer multivariate sequences and larger datasets,
  with stronger regularization against overfitting.
- A three-expert gate could change its output layer from two logits to three
  logits for ARIMA + GRU + Transformer.

