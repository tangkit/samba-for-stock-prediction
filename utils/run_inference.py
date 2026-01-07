# -*- coding: utf-8 -*-
"""
Quick inference script to run SAMBA on a saved checkpoint and dataset.

Usage:
    python utils/run_inference.py \
        --dataset Dataset/combined_dataframe_AV_rebuilt.csv \
        --model-path SAMBA_Model/results/best_model.pth \
        --out-prefix outputs/msft_run
"""

import argparse
import os
import torch
import numpy as np
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_config import get_paper_config  # noqa: E402
from models import SAMBA  # noqa: E402
from utils import prepare_data  # noqa: E402


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_inference(dataset_path: str, model_path: str, out_prefix: str, override_latest_price: float = None):
    device = get_device()
    print(f"Using device: {device}")

    # Load config and align seq_in/seq_out with data settings
    model_args, config = get_paper_config()

    train_loader, val_loader, test_loader, mmn, num_features, price_min, price_max, base_split = prepare_data(
        csv_file=dataset_path,
        window=config.lag,
        predict=config.horizon,
        test_ratio=config.test_ratio,
        val_ratio=config.val_ratio,
        device=device,
    )
    # Infer feature names (inputs exclude Price)
    df_cols = pd.read_csv(dataset_path, nrows=1).columns.tolist()
    feature_names = [c for c in df_cols if c not in {"Date", "Name"}][1:num_features+1]

    model_args.vocab_size = num_features
    model_args.seq_in = config.lag
    model_args.seq_out = config.horizon

    model = SAMBA(
        model_args,
        config.hid,
        config.lag,
        config.horizon,
        config.embed_dim,
        config.cheb_k,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Summarize learned graph neighbors
    with torch.no_grad():
        adj_embed = model.adj  # (N, embed)
        gamma = model.gamma
        N = adj_embed.size(0)
        E_A_expanded = adj_embed.unsqueeze(0).expand(N, N, -1)
        E_A_T_expanded = adj_embed.unsqueeze(1).expand(N, N, -1)
        dist = torch.sum((E_A_expanded - E_A_T_expanded) ** 2, dim=2)
        A = torch.softmax(-gamma * dist, dim=1)
        top_k = min(5, N)
        print("=== Learned graph top neighbors per feature ===")
        for i in range(N):
            neighbors = torch.topk(A[i], k=top_k).indices.tolist()
            names = [feature_names[j] if j < len(feature_names) else f"f{j}" for j in neighbors]
            weights = [A[i, j].item() for j in neighbors]
            fname = feature_names[i] if i < len(feature_names) else f"f{i}"
            pairs = ", ".join([f"{n}:{w:.3f}" for n, w in zip(names, weights)])
            print(f"{fname} -> {pairs}")

    preds = []
    trues = []
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            out = model(data)  # (B, horizon, 1)
            preds.append(out.cpu())
            trues.append(target.cpu())

    y_pred = torch.cat(preds, dim=0)  # (N, horizon, 1) returns
    y_true = torch.cat(trues, dim=0)  # (N, horizon, 1) returns

    # Reconstruct prices per horizon using the base price (end of input window)
    base_test = base_split["test"].numpy()
    base_for_pred = base_test.copy()
    if override_latest_price is not None:
        base_for_pred[-1] = override_latest_price
        print(f"Overriding latest base price for prediction to {override_latest_price}")
    p_pred = base_for_pred[:, None] * (1.0 + y_pred.numpy()[:, :, 0])  # shape (N, horizon)
    p_true = base_test[:, None] * (1.0 + y_true.numpy()[:, :, 0])  # shape (N, horizon)

    # Build target dates per horizon for the test split to align plots properly
    df_dates = pd.read_csv(dataset_path, parse_dates=["Date"])
    df_dates = df_dates.drop(columns=["Name"])
    df_dates["Target"] = (df_dates["Price"].pct_change().shift(-1) > 0).astype(int)
    df_dates.dropna(inplace=True)
    dates_array = df_dates["Date"].to_numpy()
    total_seq = len(dates_array) - config.lag - config.horizon + 1
    test_len = len(test_loader.dataset)
    val_len = int(config.val_ratio * total_seq)
    train_len = total_seq - test_len - val_len

    # target_dates shape: (total_seq, horizon)
    target_dates = []
    for i in range(total_seq):
        base_idx = i + config.lag - 1
        horizon_idxs = base_idx + np.arange(1, config.horizon + 1)
        target_dates.append(dates_array[horizon_idxs])
    target_dates = np.stack(target_dates, axis=0)
    test_dates = target_dates[-test_len:]

    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    np.save(f"{out_prefix}_pred.npy", p_pred)
    np.save(f"{out_prefix}_true.npy", p_true)
    print(f"Saved predictions to {out_prefix}_pred.npy and {out_prefix}_true.npy")
    print(f"Shapes -> pred: {p_pred.shape}, true: {p_true.shape}")

    # Backtest plots for each horizon step over the last 252 points (trading year), aligned by target date
    horizon = 1 if p_pred.ndim == 1 else p_pred.shape[1]
    n = min(252, p_pred.shape[0])

    # Plot each horizon separately with aligned target dates
    for h in range(horizon):
        pred_series = p_pred[:, h] if p_pred.ndim > 1 else p_pred
        true_series = p_true[:, h] if p_true.ndim > 1 else p_true
        dates_series = test_dates[:, h]

        pred_tail = pred_series[-n:]
        true_tail = true_series[-n:]
        dates_tail = dates_series[-n:]

        sns.set_style("whitegrid")
        plt.figure(figsize=(10, 5))
        plt.plot(dates_tail, true_tail, label="Actual", color="#1f77b4")
        plt.plot(dates_tail, pred_tail, label="Predicted", color="#ff7f0e")
        plt.title(f"Backtest (last {n} trading days, horizon step {h+1})")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plot_path = f"{out_prefix}_backtest_h{h+1}.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved backtest plot to {plot_path}")

    # Multistep forecast plot for the most recent window (if horizon > 1)
    if horizon > 1:
        latest_pred = p_pred[-1, :] if p_pred.ndim > 1 else p_pred[-horizon:]
        latest_true = p_true[-1, :] if (p_true.ndim > 1 and p_true.shape[1] == horizon) else None
        latest_dates = pd.to_datetime(test_dates[-1, :])

        sns.set_style("whitegrid")
        plt.figure(figsize=(9, 4))
        plt.plot(latest_dates, latest_pred, marker="o", label="Forecasted")
        if latest_true is not None:
            plt.plot(latest_dates, latest_true, marker="o", label="Actual (aligned)")
        plt.title(f"Most Recent Multi-step Forecast (horizon={horizon})")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        multi_plot_path = f"{out_prefix}_multistep.png"
        plt.savefig(multi_plot_path, dpi=150)
        plt.close()
        print(f"Saved multistep plot to {multi_plot_path}")

        # Forecast-only plot beyond the last observed date (all horizons on one chart, no actuals)
        last_date = df_dates["Date"].max()
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
        plt.figure(figsize=(9, 5))
        plt.plot(future_dates, latest_pred, marker="o", label=[f"h={i+1}" for i in range(horizon)])
        plt.title(f"Forward Forecasts beyond {last_date.date()} (no actuals)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend(title="Horizon")
        # Tighten x-axis to the forecast window and format ticks
        pad = pd.Timedelta(days=2)
        plt.xlim(future_dates[0] - pad, future_dates[-1] + pad)
        ax = plt.gca()
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        forecast_only_path = f"{out_prefix}_forecast_only.png"
        plt.savefig(forecast_only_path, dpi=150)
        plt.close()
        print(f"Saved forward-only forecast plot to {forecast_only_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to CSV (e.g., Dataset/combined_dataframe_AV_rebuilt.csv)")
    parser.add_argument("--model-path", required=True, help="Path to best_model.pth")
    parser.add_argument("--out-prefix", default="outputs/preds", help="Prefix for output npy files")
    parser.add_argument("--override-latest-price", type=float, default=None, help="Optional latest price to anchor the most recent window's forecast")
    args = parser.parse_args()
    run_inference(args.dataset, args.model_path, args.out_prefix, override_latest_price=args.override_latest_price)
