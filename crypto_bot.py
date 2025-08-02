import os
import ccxt
import pandas as pd
import numpy as np
import talib
import backtrader as bt
import asyncio
import logging
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from cryptography.fernet import Fernet
import requests
import yaml
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Securely handle API keys
def load_api_keys():
    key = os.getenv('ENCRYPTION_KEY').encode()
    cipher = Fernet(key)
    encrypted_api_key = os.getenv('BINANCE_API_KEY').encode()
    encrypted_api_secret = os.getenv('BINANCE_API_SECRET').encode()
    api_key = cipher.decrypt(encrypted_api_key).decode()
    api_secret = cipher.decrypt(encrypted_api_secret).decode()
    return api_key, api_secret

# Configuration
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Exchange setup
api_key, api_secret = load_api_keys()
exchange = ccxt.binance({
    'apiKey': api_key,
    'secret': api_secret,
    'enableRateLimit': True,
})

# Trading pairs
PAIRS = config['pairs']  # ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']
CAPITAL = config['capital']  # e.g., 1000 USDT
POSITION_SIZE = config['position_size']  # e.g., 0.02 (2%)
STOP_LOSS = config['stop_loss']  # e.g., 0.05 (5%)
DAILY_LOSS_LIMIT = config['daily_loss_limit']  # e.g., 0.03 (3%)

# LSTM Model for Strategy Performance Prediction
class LSTMModel(nn.Module):
    def __init__(self, input_size=5, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Strategy Definitions
class MovingAverageCrossover(bt.Strategy):
    params = (('short_period', 50), ('long_period', 200),)
    def __init__(self):
        self.sma_short = bt.indicators.SimpleMovingAverage(self.data.close, period=self.params.short_period)
        self.sma_long = bt.indicators.SimpleMovingAverage(self.data.close, period=self.params.long_period)
        self.sentiment = 0  # Placeholder for sentiment

    def next(self):
        if self.sma_short > self.sma_long and not self.position:
            self.buy(size=self.calculate_size() * (1 + self.sentiment * 0.1))
        elif self.sma_short < self.sma_long and self.position:
            self.sell(size=self.position.size)

    def calculate_size(self):
        return (CAPITAL * POSITION_SIZE) / self.data.close[0]

class RSIStrategy(bt.Strategy):
    params = (('rsi_period', 14), ('rsi_low', 30), ('rsi_high', 70),)
    def __init__(self):
        self.rsi = bt.indicators.RSI(self.data.close, period=self.params.rsi_period)
        self.sentiment = 0

    def next(self):
        if self.rsi < self.params.rsi_low and not self.position:
            self.buy(size=self.calculate_size() * (1 + self.sentiment * 0.1))
        elif self.rsi > self.params.rsi_high and self.position:
            self.sell(size=self.position.size)

    def calculate_size(self):
        return (CAPITAL * POSITION_SIZE) / self.data.close[0]

class MACDStrategy(bt.Strategy):
    params = (('macd1', 12), ('macd2', 26), ('signal', 9),)
    def __init__(self):
        self.macd = bt.indicators.MACD(self.data.close, period_me1=self.params.macd1,
                                       period_me2=self.params.macd2, period_signal=self.params.signal)
        self.sentiment = 0

    def next(self):
        if self.macd.macd > self.macd.signal and not self.position:
            self.buy(size=self.calculate_size() * (1 + self.sentiment * 0.1))
        elif self.macd.macd < self.macd.signal and self.position:
            self.sell(size=self.position.size)

    def calculate_size(self):
        return (CAPITAL * POSITION_SIZE) / self.data.close[0]

class BollingerBandsStrategy(bt.Strategy):
    params = (('period', 20), ('devfactor', 2),)
    def __init__(self):
        self.bb = bt.indicators.BollingerBands(self.data.close, period=self.params.period, devfactor=self.params.devfactor)
        self.sentiment = 0

    def next(self):
        if self.data.close < self.bb.bot and not self.position:
            self.buy(size=self.calculate_size() * (1 + self.sentiment * 0.1))
        elif self.data.close > self.bb.top and self.position:
            self.sell(size=self.position.size)

    def calculate_size(self):
        return (CAPITAL * POSITION_SIZE) / self.data.close[0]

class MomentumStrategy(bt.Strategy):
    def __init__(self):
        self.prev_close = self.data.close(-1)
        self.sentiment = 0

    def next(self):
        if self.data.close > self.prev_close and not self.position:
            self.buy(size=self.calculate_size() * (1 + self.sentiment * 0.1))
        elif self.data.close < self.prev_close and self.position:
            self.sell(size=self.position.size)

    def calculate_size(self):
        return (CAPITAL * POSITION_SIZE) / self.data.close[0]

STRATEGIES = {
    'sma': MovingAverageCrossover,
    'rsi': RSIStrategy,
    'macd': MACDStrategy,
    'bb': BollingerBandsStrategy,
    'momentum': MomentumStrategy
}

# Data Fetching
def fetch_ohlcv(symbol, timeframe='1h', days=60):
    since = exchange.milliseconds() - days * 24 * 60 * 60 * 1000
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

# News Sentiment (Mock API, replace with real API like NewsAPI)
def fetch_sentiment(symbol):
    try:
        # Placeholder: Replace with real API call (e.g., NewsAPI)
        response = requests.get(f"https://mock-news-api.com/sentiment/{symbol.split('/')[0]}")
        sentiment = response.json().get('sentiment', 0)  # -1 to 1
        return max(min(sentiment, 1), -1)
    except Exception as e:
        logger.error(f"Sentiment fetch error: {e}")
        return 0

# Backtesting
def backtest_strategy(strategy_class, df, sentiment):
    cerebro = bt.Cerebro()
    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)
    cerebro.addstrategy(strategy_class, sentiment=sentiment)
    cerebro.broker.setcash(CAPITAL)
    cerebro.broker.setcommission(commission=0.001)  # 0.1% fee
    cerebro.run()
    return cerebro.broker.getvalue() - CAPITAL  # Net profit

# LSTM Prediction
def prepare_lstm_data(df, strategy_profits):
    X, y = [], []
    for i in range(len(strategy_profits) - 10):
        X.append(strategy_profits[i:i+10])  # 10-day window
        y.append(strategy_profits[i+10])    # Next day profit
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def train_lstm(X, y):
    model = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(50):
        outputs = model(X)
        loss = criterion(outputs, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def predict_strategy_performance(df, strategy_profits):
    X, _ = prepare_lstm_data(df, strategy_profits)
    model = train_lstm(X, torch.tensor(strategy_profits[10:], dtype=torch.float32))
    with torch.no_grad():
        pred = model(X[-1].unsqueeze(0)).item()
    return pred

# Update execute_trade to be synchronous (remove 'async def' and 'await')
def execute_trade(symbol, strategy_class, sentiment):
    df = fetch_ohlcv(symbol, '1h', 1)  # Last 24h for signal
    cerebro = bt.Cerebro()
    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)
    cerebro.addstrategy(strategy_class, sentiment=sentiment)
    cerebro.broker.setcash(CAPITAL)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.run()
    if cerebro.broker.getposition(data).size > 0:
        size = (CAPITAL * POSITION_SIZE) / df['close'].iloc[-1]
        try:
            order = exchange.create_market_buy_order(symbol, size)
            logger.info(f"Buy order placed: {symbol}, Size: {size}")
        except Exception as e:
            logger.error(f"Trade execution error: {e}")

# Make daily_trading synchronous (remove 'async def' and 'await')
def daily_trading():
    logger.info("Starting daily trading cycle")
    daily_loss = 0
    for symbol in PAIRS:
        df = fetch_ohlcv(symbol, '1h', 60)
        sentiment = fetch_sentiment(symbol)
        strategy_profits = {}
        
        # Backtest each strategy
        for name, strategy in STRATEGIES.items():
            profit = backtest_strategy(strategy, df, sentiment)
            strategy_profits[name] = profit
        
        # LSTM prediction for strategy selection
        best_strategy = max(strategy_profits, key=lambda x: predict_strategy_performance(df, [strategy_profits[x]] * 60))
        if strategy_profits[best_strategy] <= 0:
            logger.info(f"No profitable strategy for {symbol}")
            continue
        
        # Check daily loss limit
        if daily_loss >= CAPITAL * DAILY_LOSS_LIMIT:
            logger.warning("Daily loss limit reached")
            break
        
        # Execute trade (remove 'await' since it's now sync)
        execute_trade(symbol, STRATEGIES[best_strategy], sentiment)
        daily_loss += max(0, -strategy_profits[best_strategy])  # Track losses



# Main entry point
if __name__ == '__main__':
    try:
        asyncio.run(daily_trading())  # Initial run for testing
        asyncio.get_event_loop().run_forever()  # Keep scheduler running
    except KeyboardInterrupt:
        logger.info("Shutting down bot")
        scheduler.shutdown()

def lambda_handler(event, context):
    daily_trading()
    return {'statusCode': 200, 'body': 'Trading cycle completed'}
