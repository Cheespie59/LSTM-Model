import yfinance as yf
import pandas as pd
# Function to get stock data
def fetch_stock_data(ticker, start=&quot;2020-01-01&quot;, end=&quot;2024-01-01&quot;):
stock = yf.download(ticker, start=start, end=end)
stock = stock[[&#39;Close&#39;]] # Use only closing prices
return stock
# Fetch example data
df = fetch_stock_data(&quot;AAPL&quot;)
df.to_csv(&quot;stock_data.csv&quot;) # Save for reuse
print(df.head())

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
# Load data
df = pd.read_csv(&quot;stock_data.csv&quot;, index_col=&quot;Date&quot;, parse_dates=True)
# Handle missing values
df.dropna(inplace=True)
# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled = scaler.fit_transform(df)
# Split into train &amp; test
train_size = int(len(df_scaled) * 0.8)
train_data, test_data = df_scaled[:train_size], df_scaled[train_size:]
# Prepare datasets
X_train, y_train = np.array(range(len(train_data))), train_data.flatten()
X_test, y_test = np.array(range(len(train_data), len(df_scaled))), test_data.flatten()

from sklearn.linear_model import LinearRegression
# Train Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train.reshape(-1, 1), y_train)
# Make Predictions
lr_predictions = lr_model.predict(X_test.reshape(-1, 1))

lr_predictions = scaler.inverse_transform(lr_predictions.reshape(-1, 1))
# Evaluate
from sklearn.metrics import mean_squared_error
lr_mse = mean_squared_error(scaler.inverse_transform(test_data), lr_predictions)
print(f&quot;Linear Regression MSE: {lr_mse}&quot;)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
# Function to prepare time-series dataset
def create_sequences(data, seq_length=10):
X, y = [], []
for i in range(len(data) - seq_length):
X.append(data[i:i+seq_length])
y.append(data[i+seq_length])
return np.array(X), np.array(y)
# Prepare LSTM Data
seq_length = 10
X_train_lstm, y_train_lstm = create_sequences(train_data, seq_length)
X_test_lstm, y_test_lstm = create_sequences(test_data, seq_length)
# Reshape for LSTM
X_train_lstm = np.reshape(X_train_lstm, (X_train_lstm.shape[0], X_train_lstm.shape[1], 1))
X_test_lstm = np.reshape(X_test_lstm, (X_test_lstm.shape[0], X_test_lstm.shape[1], 1))
# Build LSTM Model
lstm_model = Sequential([
LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
LSTM(50, return_sequences=False),
Dense(25),
Dense(1)
])
# Compile &amp; Train
lstm_model.compile(optimizer=&quot;adam&quot;, loss=&quot;mean_squared_error&quot;)
lstm_model.fit(X_train_lstm, y_train_lstm, epochs=20, batch_size=16, verbose=1)
# Make Predictions
lstm_predictions = lstm_model.predict(X_test_lstm)
lstm_predictions = scaler.inverse_transform(lstm_predictions)
# Evaluate
lstm_mse = mean_squared_error(scaler.inverse_transform(y_test_lstm.reshape(-1, 1)),
lstm_predictions)
print(f&quot;LSTM MSE: {lstm_mse}&quot;)

from flask import Flask, request, jsonify, render_template
app = Flask(__name__)
@app.route(&quot;/&quot;)
def home():
return render_template(&quot;index.html&quot;)
@app.route(&quot;/predict&quot;, methods=[&quot;POST&quot;])
def predict():
data = request.json
days_ahead = int(data.get(&quot;days&quot;, 1))
future_x = np.array(range(len(df_scaled), len(df_scaled) + days_ahead)).reshape(-1, 1)
lr_future_predictions = lr_model.predict(future_x)
lr_future_predictions = scaler.inverse_transform(lr_future_predictions.reshape(-1,
1)).flatten().tolist()
return jsonify({&quot;linear_regression&quot;: lr_future_predictions})
if __name__ == &quot;__main__&quot;:
app.run(debug=True)

&lt;!DOCTYPE html&gt;
&lt;html lang=&quot;en&quot;&gt;
&lt;head&gt;
&lt;meta charset=&quot;UTF-8&quot;&gt;
&lt;meta name=&quot;viewport&quot; content=&quot;width=device-width, initial-scale=1.0&quot;&gt;
&lt;title&gt;Stock Price Prediction&lt;/title&gt;
&lt;script src=&quot;https://cdn.jsdelivr.net/npm/chart.js&quot;&gt;&lt;/script&gt;
&lt;/head&gt;
&lt;body&gt;
&lt;h2&gt;Stock Price Prediction&lt;/h2&gt;
&lt;label&gt;Days to Predict:&lt;/label&gt;
&lt;input type=&quot;number&quot; id=&quot;daysInput&quot; value=&quot;5&quot;&gt;
&lt;button onclick=&quot;predictStock()&quot;&gt;Predict&lt;/button&gt;
&lt;canvas id=&quot;stockChart&quot;&gt;&lt;/canvas&gt;
&lt;script&gt;
async function predictStock() {
let days = document.getElementById(&quot;daysInput&quot;).value;
let response = await fetch(&quot;/predict&quot;, {
method: &quot;POST&quot;,
headers: { &quot;Content-Type&quot;: &quot;application/json&quot; },
body: JSON.stringify({ days: days })
});

let data = await response.json();
let predictions = data.linear_regression;
let labels = [];
for (let i = 1; i &lt;= predictions.length; i++) {
labels.push(&quot;Day &quot; + i);
}
new Chart(document.getElementById(&quot;stockChart&quot;), {
type: &quot;line&quot;,
data: {
labels: labels,
datasets: [{
label: &quot;Predicted Stock Price&quot;,
data: predictions,
borderColor: &quot;blue&quot;,
fill: false
}]
}
});
}
&lt;/script&gt;
&lt;/body&gt;
&lt;/html&gt;