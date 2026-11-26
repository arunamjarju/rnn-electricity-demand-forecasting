# Hands-on interview demo

In Windows PowerShell, open the project folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe forecast.py
```

1. Show the forecast plot and explain how the RNN updates its hidden state as each hourly value enters the model.
2. Point out the chronological split. Explain why future observations cannot take part in fitting the scaler or training the model.
3. Compare the RNN with the stronger baseline, the same hour yesterday. Explain why that is a more informative benchmark for daily seasonality than simply repeating the previous hour.

## Try a shorter observation window

```powershell
.venv\Scripts\python.exe forecast.py --window 6 --output my-results/window-6
```

Compare the test MAE and forecast plot with the 24-hour run. Both configurations use the same test target hours. Treat the comparison as a demonstration. For model development, choose settings using validation data and evaluate the final choice on fresh future data.
