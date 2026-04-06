import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import yfinance as yf
 
# Load historical stock prices (e.g., Apple)
df = yf.download("AAPL", start="2020-01-01", end="2023-01-01")
data = df["Close"]
 
# Plot raw data
plt.figure(figsize=(10, 4))
plt.plot(data)
plt.title("Apple Stock Price")
plt.ylabel("Price ($)")
plt.grid(True)
plt.show()
 
# Fit ARIMA model (p=5, d=1, q=2)
model = ARIMA(data, order=(5, 1, 2))
model_fit = model.fit()
 
# Forecast next 30 days
forecast = model_fit.forecast(steps=30)
 
# Plot forecast
plt.figure(figsize=(10, 4))
plt.plot(data, label="Historical")
plt.plot(pd.date_range(data.index[-1], periods=30, freq='B'), forecast, label="Forecast")
plt.title("ARIMA Forecast – AAPL")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(True)
plt.show()