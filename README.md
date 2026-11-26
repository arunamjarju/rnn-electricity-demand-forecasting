# Next-Hour Electricity Demand Forecasting with an RNN

**Dr. Aruna M. Jarju · Machine Learning Portfolio**

Can a recurrent neural network forecast next-hour electricity demand more accurately than persistence or a daily seasonal baseline? This project uses a reproducible simulated series with daily and weekly patterns and random noise.

## Reference results

| Forecast | Test MAE (simulated demand units) |
| --- | ---: |
| Repeat the previous hour | 2.664 |
| Repeat the same hour yesterday | 2.248 |
| Recurrent neural network | **1.677** |

On the 192-hour test segment, the RNN reduced mean absolute error by about 25% compared with the seasonal baseline. This is a one-step-ahead simulation with actual past observations available at each forecast. The result does not establish performance on real grid data or on forecasts made several hours in advance.

![Observed demand and forecasts for the first 72 hours of the test segment](results/forecast.png)

## Method

The script splits 960 hourly observations chronologically into 24 training days, 8 validation days, and 8 test days. It estimates scaling statistics only from the training period. Each forecast uses the preceding 24 observed hours, including observations from the previous partition when needed. The validation period selects the checkpoint.

The NumPy implementation uses a 16-unit tanh recurrent state and a linear output. It trains with backpropagation through time and clips gradients by their global norm.

## Reproduce

Use Python 3.12. The script generates its own data and runs on a CPU.

```sh
python -m pip install -r requirements.txt
python forecast.py
```

The run writes metrics and a plot to `my-results/`. See the [reference metrics](results/metrics.json) and [hands-on interview guide](HANDS_ON.md).
