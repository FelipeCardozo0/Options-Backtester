"""
Data provider for fetching stock prices and options data.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataProvider:
    """
    Handles data acquisition from various sources (primarily yfinance).
    """

    def __init__(self, symbol: str, start_date: str, end_date: str):
        """
        Initialize the data provider.

        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.ticker = yf.Ticker(symbol)
        self._stock_data = None
        self._options_data = {}

    def get_stock_data(self, refresh: bool = False) -> pd.DataFrame:
        """
        Fetch historical stock price data.

        Args:
            refresh: Whether to refresh cached data

        Returns:
            DataFrame with OHLCV data
        """
        if self._stock_data is None or refresh:
            try:
                self._stock_data = self.ticker.history(
                    start=self.start_date,
                    end=self.end_date,
                    auto_adjust=True,
                    back_adjust=True
                )

                # Add technical indicators
                self._add_technical_indicators()

                logger.info(
                    f"Fetched {len(self._stock_data)} days of data for {self.symbol}")

            except Exception as e:
                logger.error(f"Error fetching stock data: {e}")
                raise

        return self._stock_data.copy()

    def _add_technical_indicators(self):
        """Add common technical indicators to stock data."""
        if self._stock_data is None:
            return

        # Simple moving averages
        self._stock_data['SMA_20'] = self._stock_data['Close'].rolling(
            20).mean()
        self._stock_data['SMA_50'] = self._stock_data['Close'].rolling(
            50).mean()

        # Exponential moving average
        self._stock_data['EMA_12'] = self._stock_data['Close'].ewm(
            span=12).mean()

        # Volatility (20-day rolling)
        returns = self._stock_data['Close'].pct_change()
        self._stock_data['Volatility'] = returns.rolling(
            20).std() * np.sqrt(252)

        # RSI
        self._stock_data['RSI'] = self._calculate_rsi(
            self._stock_data['Close'])

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def get_options_data(self, expiration_dates: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch options chain data for given expiration dates.

        Args:
            expiration_dates: List of expiration dates in 'YYYY-MM-DD' format

        Returns:
            Dictionary with expiration dates as keys and options DataFrames as values
        """
        if expiration_dates is None:
            # Get all available expiration dates
            expiration_dates = self.ticker.options

        options_data = {}

        for exp_date in expiration_dates:
            try:
                option_chain = self.ticker.option_chain(exp_date)

                # Combine calls and puts
                calls = option_chain.calls.copy()
                puts = option_chain.puts.copy()

                calls['type'] = 'call'
                puts['type'] = 'put'

                combined = pd.concat([calls, puts], ignore_index=True)
                combined['expiration'] = exp_date
                combined['symbol'] = self.symbol

                options_data[exp_date] = combined

                logger.info(
                    f"Fetched options data for {exp_date}: {len(combined)} contracts")

            except Exception as e:
                logger.warning(f"Could not fetch options for {exp_date}: {e}")
                continue

        self._options_data.update(options_data)
        return options_data

    def get_current_price(self) -> float:
        """Get the most recent stock price."""
        if self._stock_data is None:
            self.get_stock_data()
        return self._stock_data['Close'].iloc[-1]

    def get_historical_volatility(self, period: int = 30) -> float:
        """
        Calculate historical volatility.

        Args:
            period: Number of days to calculate volatility over

        Returns:
            Annualized historical volatility
        """
        if self._stock_data is None:
            self.get_stock_data()

        returns = self._stock_data['Close'].pct_change().dropna()

        if len(returns) < period:
            period = len(returns)

        vol = returns.tail(period).std() * np.sqrt(252)
        return vol

    def get_dividend_yield(self) -> float:
        """Get the current dividend yield."""
        try:
            info = self.ticker.info
            return info.get('dividendYield', 0.0) or 0.0
        except:
            return 0.0

    def filter_options_by_criteria(
        self,
        options_df: pd.DataFrame,
        min_volume: int = 10,
        min_open_interest: int = 50,
        max_bid_ask_spread: float = 0.5
    ) -> pd.DataFrame:
        """
        Filter options based on liquidity criteria.

        Args:
            options_df: Options DataFrame
            min_volume: Minimum daily volume
            min_open_interest: Minimum open interest
            max_bid_ask_spread: Maximum bid-ask spread

        Returns:
            Filtered options DataFrame
        """
        filtered = options_df.copy()

        # Filter by volume
        filtered = filtered[filtered['volume'] >= min_volume]

        # Filter by open interest
        filtered = filtered[filtered['openInterest'] >= min_open_interest]

        # Filter by bid-ask spread
        spread = filtered['ask'] - filtered['bid']
        filtered = filtered[spread <= max_bid_ask_spread]

        # Remove options with zero bid or ask
        filtered = filtered[(filtered['bid'] > 0) & (filtered['ask'] > 0)]

        return filtered

    def save_data(self, filepath: str, data_type: str = 'stock'):
        """
        Save data to CSV file.

        Args:
            filepath: Path to save the data
            data_type: Type of data to save ('stock' or 'options')
        """
        try:
            if data_type == 'stock' and self._stock_data is not None:
                self._stock_data.to_csv(filepath)
                logger.info(f"Stock data saved to {filepath}")

            elif data_type == 'options' and self._options_data:
                # Combine all options data
                all_options = pd.concat(
                    self._options_data.values(), ignore_index=True)
                all_options.to_csv(filepath, index=False)
                logger.info(f"Options data saved to {filepath}")

        except Exception as e:
            logger.error(f"Error saving data: {e}")
            raise

