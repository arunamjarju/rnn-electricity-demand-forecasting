"""Train a recurrent network to forecast next-hour simulated electricity demand."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def demand_series():
    rng = np.random.default_rng(42)
    hour = np.arange(24 * 40)
    return (
        100 + 12 * np.sin(2 * np.pi * hour / 24)
        + 4 * np.cos(2 * np.pi * hour / 12)
        + 3 * np.sin(2 * np.pi * hour / 168)
        + rng.normal(0, 1.5, hour.size)
    )


def forward(windows, weights):
    input_weights, recurrent_weights, hidden_bias, readout, output_bias = weights
    states = [np.zeros((len(windows), len(readout)))]
    for step in windows.T:
        hidden = np.tanh(step[:, None] * input_weights + states[-1] @ recurrent_weights + hidden_bias)
        states.append(hidden)
    return states[-1] @ readout + output_bias[0], states


def update(windows, targets, weights, learning_rate):
    predictions, states = forward(windows, weights)
    residual_grad = 2 * (predictions - targets) / len(targets)
    gradients = [np.zeros_like(weight) for weight in weights]
    gradients[3] = states[-1].T @ residual_grad
    gradients[4][0] = residual_grad.sum()
    state_grad = residual_grad[:, None] * weights[3]
    for step in range(windows.shape[1] - 1, -1, -1):
        activation_grad = state_grad * (1 - states[step + 1] ** 2)
        gradients[0] += windows[:, step] @ activation_grad
        gradients[1] += states[step].T @ activation_grad
        gradients[2] += activation_grad.sum(axis=0)
        state_grad = activation_grad @ weights[1].T
    norm = np.sqrt(sum(np.sum(grad ** 2) for grad in gradients))
    scale = learning_rate / max(1.0, norm)
    for weight, grad in zip(weights, gradients):
        weight -= scale * grad


def train(windows, targets, train_mask, validation_mask, epochs):
    rng = np.random.default_rng(7)
    hidden_size = 16
    weights = [
        rng.normal(0, 0.4, hidden_size),
        rng.normal(0, 0.2, (hidden_size, hidden_size)),
        np.zeros(hidden_size),
        rng.normal(0, 0.2, hidden_size),
        np.zeros(1),
    ]
    best_loss = np.inf
    train_indices = np.flatnonzero(train_mask)
    for epoch in range(1, epochs + 1):
        shuffled = rng.permutation(train_indices)
        for start in range(0, len(shuffled), 32):
            batch = shuffled[start:start + 32]
            update(windows[batch], targets[batch], weights, learning_rate=0.025)
        predicted, _ = forward(windows[validation_mask], weights)
        loss = np.mean((predicted - targets[validation_mask]) ** 2)
        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch
            best_weights = [weight.copy() for weight in weights]
    return best_weights, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("my-results"))
    args = parser.parse_args()
    series = demand_series()
    train_end, validation_end = 576, 768
    if not 1 <= args.window < train_end or args.epochs < 1:
        parser.error("Use a window from 1 to 575 and at least one epoch.")

    center, spread = series[:train_end].mean(), series[:train_end].std()
    normalized = (series - center) / spread
    windows = sliding_window_view(normalized, args.window)[:-1]
    target_hours = np.arange(args.window, len(series))
    train_mask = target_hours < train_end
    validation_mask = (target_hours >= train_end) & (target_hours < validation_end)
    test_mask = target_hours >= validation_end
    weights, best_epoch = train(windows, normalized[target_hours], train_mask,
                                validation_mask, args.epochs)

    hours = target_hours[test_mask]
    actual = series[hours]
    forecast = {
        "Last hour": series[hours - 1],
        "Same hour yesterday": series[hours - 24],
        "RNN": forward(windows[test_mask], weights)[0] * spread + center,
    }
    metrics = {
        "window": args.window,
        "best_epoch": best_epoch,
        "training_targets": int(train_mask.sum()),
        "validation_targets": int(validation_mask.sum()),
        "test_targets": len(hours),
        "test_mae": {name: float(np.abs(values - actual).mean())
                     for name, values in forecast.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(metrics, indent=2)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)

    plt.switch_backend("Agg")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    first_three_days = slice(0, 72)
    ax.plot(hours[first_three_days], actual[first_three_days], label="Observed", color="#172945")
    for name in ("Same hour yesterday", "RNN"):
        ax.plot(hours[first_three_days], forecast[name][first_three_days], label=name, alpha=0.85)
    ax.set(title="Next-hour forecasts on simulated demand", xlabel="Hour index",
           ylabel="Demand (simulated units)")
    ax.legend()
    fig.savefig(args.output / "forecast.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
