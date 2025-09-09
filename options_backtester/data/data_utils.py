"""
Utility functions for data processing and manipulation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataUtils:
    """
    Utility functions for data processing and manipulation.
    """

    @staticmethod
    def calculate_returns(prices: pd.Series, method: str = 'simple') -> pd.Series:
        """
        Calculate returns from price series.

        Args:
            prices: Price series
            method: 'simple' or 'log'

        Returns:
            Returns series
        """
        if method == 'simple':
            return prices.pct_change()
        elif method == 'log':
            return np.log(prices / prices.shift(1))
        else:
            raise ValueError("Method must be 'simple' or 'log'")

    @staticmethod
    def calculate_rolling_volatility(
        returns: pd.Series,
        window: int = 30,
        annualize: bool = True
    ) -> pd.Series:
        """
        Calculate rolling volatility.

        Args:
            returns: Returns series
            window: Rolling window size
            annualize: Whether to annualize the volatility

        Returns:
            Rolling volatility series
        """
        vol = returns.rolling(window).std()

        if annualize:
            vol = vol * np.sqrt(252)  # Assuming 252 trading days

        return vol

    @staticmethod
    def resample_data(data: pd.DataFrame, frequency: str) -> pd.DataFrame:
        """
        Resample data to different frequency.

        Args:
            data: Input DataFrame with datetime index
            frequency: Target frequency ('D', 'W', 'M', etc.)

        Returns:
            Resampled DataFrame
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have datetime index for resampling")

        # Define aggregation rules for different columns
        agg_rules = {}

        for col in data.columns:
            if col.lower() in ['open']:
                agg_rules[col] = 'first'
            elif col.lower() in ['close']:
                agg_rules[col] = 'last'
            elif col.lower() in ['high']:
                agg_rules[col] = 'max'
            elif col.lower() in ['low']:
                agg_rules[col] = 'min'
            elif col.lower() in ['volume']:
                agg_rules[col] = 'sum'
            else:
                agg_rules[col] = 'last'  # Default to last value

        resampled = data.resample(frequency).agg(agg_rules)

        return resampled.dropna()

    @staticmethod
    def align_data(*dataframes: pd.DataFrame) -> List[pd.DataFrame]:
        """
        Align multiple DataFrames to common date range.

        Args:
            dataframes: Variable number of DataFrames to align

        Returns:
            List of aligned DataFrames
        """
        if not dataframes:
            return []

        # Find common date range
        start_dates = [df.index.min() for df in dataframes if not df.empty]
        end_dates = [df.index.max() for df in dataframes if not df.empty]

        if not start_dates or not end_dates:
            return list(dataframes)

        common_start = max(start_dates)
        common_end = min(end_dates)

        # Align all DataFrames to common range
        aligned = []
        for df in dataframes:
            if df.empty:
                aligned.append(df)
            else:
                aligned_df = df.loc[common_start:common_end]
                aligned.append(aligned_df)

        return aligned

    @staticmethod
    def fill_missing_data(
        data: pd.DataFrame,
        method: str = 'forward',
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Fill missing data in DataFrame.

        Args:
            data: Input DataFrame
            method: Fill method ('forward', 'backward', 'interpolate')
            limit: Maximum number of consecutive NaNs to fill

        Returns:
            DataFrame with missing data filled
        """
        filled_data = data.copy()

        if method == 'forward':
            filled_data = filled_data.fillna(method='ffill', limit=limit)
        elif method == 'backward':
            filled_data = filled_data.fillna(method='bfill', limit=limit)
        elif method == 'interpolate':
            filled_data = filled_data.interpolate(limit=limit)
        else:
            raise ValueError(
                "Method must be 'forward', 'backward', or 'interpolate'")

        return filled_data

    @staticmethod
    def detect_outliers(
        data: pd.Series,
        method: str = 'iqr',
        threshold: float = 1.5
    ) -> pd.Series:
        """
        Detect outliers in data series.

        Args:
            data: Input data series
            method: Detection method ('iqr', 'zscore')
            threshold: Threshold for outlier detection

        Returns:
            Boolean series indicating outliers
        """
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            outliers = (data < lower_bound) | (data > upper_bound)

        elif method == 'zscore':
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = z_scores > threshold

        else:
            raise ValueError("Method must be 'iqr' or 'zscore'")

        return outliers

    @staticmethod
    def calculate_correlation_matrix(
        data: pd.DataFrame,
        method: str = 'pearson'
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix.

        Args:
            data: Input DataFrame
            method: Correlation method ('pearson', 'spearman', 'kendall')

        Returns:
            Correlation matrix
        """
        return data.corr(method=method)

    @staticmethod
    def create_lagged_features(
        data: pd.Series,
        lags: List[int],
        prefix: str = 'lag'
    ) -> pd.DataFrame:
        """
        Create lagged features from time series.

        Args:
            data: Input time series
            lags: List of lag periods
            prefix: Prefix for column names

        Returns:
            DataFrame with lagged features
        """
        lagged_df = pd.DataFrame(index=data.index)

        for lag in lags:
            lagged_df[f'{prefix}_{lag}'] = data.shift(lag)

        return lagged_df

    @staticmethod
    def calculate_drawdown(returns: pd.Series) -> pd.Series:
        """
        Calculate drawdown series from returns.

        Args:
            returns: Returns series

        Returns:
            Drawdown series
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        return drawdown

    @staticmethod
    def calculate_max_drawdown(returns: pd.Series) -> float:
        """
        Calculate maximum drawdown from returns.

        Args:
            returns: Returns series

        Returns:
            Maximum drawdown value
        """
        drawdown = DataUtils.calculate_drawdown(returns)
        return drawdown.min()

    @staticmethod
    def split_train_test(
        data: pd.DataFrame,
        test_size: float = 0.2,
        shuffle: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and testing sets.

        Args:
            data: Input DataFrame
            test_size: Proportion of data for testing
            shuffle: Whether to shuffle data before splitting

        Returns:
            Tuple of (train_data, test_data)
        """
        if shuffle:
            data = data.sample(frac=1).reset_index(drop=True)

        split_idx = int(len(data) * (1 - test_size))

        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]

        return train_data, test_data

    @staticmethod
    def validate_data_quality(data: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality and return summary.

        Args:
            data: Input DataFrame

        Returns:
            Dictionary with data quality metrics
        """
        quality_report = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'missing_values': data.isnull().sum().to_dict(),
            'duplicate_rows': data.duplicated().sum(),
            'data_types': data.dtypes.to_dict(),
            'memory_usage': data.memory_usage(deep=True).sum(),
            'date_range': None
        }

        # Check for date range if datetime index
        if isinstance(data.index, pd.DatetimeIndex):
            quality_report['date_range'] = (data.index.min(), data.index.max())

        # Check for potential data issues
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        quality_report['infinite_values'] = {}
        quality_report['negative_values'] = {}

        for col in numeric_columns:
            quality_report['infinite_values'][col] = np.isinf(data[col]).sum()
            quality_report['negative_values'][col] = (data[col] < 0).sum()

        return quality_report

