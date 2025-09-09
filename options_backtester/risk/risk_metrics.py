"""
Comprehensive risk metrics calculation for options portfolios.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class RiskMetrics:
    """
    Comprehensive risk metrics calculator for options trading portfolios.
    """

    def __init__(self, confidence_levels: List[float] = None):
        """
        Initialize risk metrics calculator.

        Args:
            confidence_levels: List of confidence levels for VaR calculations
        """
        self.confidence_levels = confidence_levels or [0.95, 0.99]
        self.trading_days_per_year = 252

    def calculate_sharpe_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            returns: Series of returns
            risk_free_rate: Risk-free rate (annualized)
            periods_per_year: Number of periods per year

        Returns:
            Sharpe ratio
        """
        if returns.empty or returns.std() == 0:
            return 0.0

        try:
            excess_returns = returns - (risk_free_rate / periods_per_year)
            sharpe = excess_returns.mean() / returns.std() * np.sqrt(periods_per_year)
            return sharpe
        except Exception as e:
            logger.warning(f"Error calculating Sharpe ratio: {e}")
            return 0.0

    def calculate_sortino_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sortino ratio (uses downside deviation instead of total volatility).

        Args:
            returns: Series of returns
            risk_free_rate: Risk-free rate (annualized)
            periods_per_year: Number of periods per year

        Returns:
            Sortino ratio
        """
        if returns.empty:
            return 0.0

        try:
            excess_returns = returns - (risk_free_rate / periods_per_year)
            downside_returns = returns[returns < 0]

            if downside_returns.empty:
                return float('inf')  # No downside risk

            downside_deviation = downside_returns.std() * np.sqrt(periods_per_year)

            if downside_deviation == 0:
                return float('inf')

            sortino = excess_returns.mean() / downside_deviation * \
                np.sqrt(periods_per_year)
            return sortino

        except Exception as e:
            logger.warning(f"Error calculating Sortino ratio: {e}")
            return 0.0

    def calculate_calmar_ratio(
        self,
        returns: pd.Series,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Calmar ratio (annualized return / max drawdown).

        Args:
            returns: Series of returns
            periods_per_year: Number of periods per year

        Returns:
            Calmar ratio
        """
        if returns.empty:
            return 0.0

        try:
            annualized_return = (
                1 + returns).prod() ** (periods_per_year / len(returns)) - 1
            max_drawdown = self.calculate_max_drawdown(returns)

            if max_drawdown == 0:
                return float('inf') if annualized_return > 0 else 0.0

            calmar = annualized_return / max_drawdown
            return calmar

        except Exception as e:
            logger.warning(f"Error calculating Calmar ratio: {e}")
            return 0.0

    def calculate_max_drawdown(self, returns: pd.Series) -> float:
        """
        Calculate maximum drawdown.

        Args:
            returns: Series of returns

        Returns:
            Maximum drawdown (positive value)
        """
        if returns.empty:
            return 0.0

        try:
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            return abs(drawdown.min())
        except Exception as e:
            logger.warning(f"Error calculating max drawdown: {e}")
            return 0.0

    def calculate_drawdown_series(self, returns: pd.Series) -> pd.Series:
        """
        Calculate drawdown series.

        Args:
            returns: Series of returns

        Returns:
            Series of drawdown values
        """
        if returns.empty:
            return pd.Series()

        try:
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            return drawdown
        except Exception as e:
            logger.warning(f"Error calculating drawdown series: {e}")
            return pd.Series()

    def calculate_value_at_risk(
        self,
        returns: pd.Series,
        confidence_level: float = 0.95,
        method: str = 'historical'
    ) -> float:
        """
        Calculate Value at Risk (VaR).

        Args:
            returns: Series of returns
            confidence_level: Confidence level (e.g., 0.95 for 95% VaR)
            method: Method to use ('historical', 'parametric', 'monte_carlo')

        Returns:
            VaR value (positive number representing potential loss)
        """
        if returns.empty:
            return 0.0

        try:
            if method == 'historical':
                return self._historical_var(returns, confidence_level)
            elif method == 'parametric':
                return self._parametric_var(returns, confidence_level)
            elif method == 'monte_carlo':
                return self._monte_carlo_var(returns, confidence_level)
            else:
                raise ValueError(f"Unknown VaR method: {method}")
        except Exception as e:
            logger.warning(f"Error calculating VaR: {e}")
            return 0.0

    def _historical_var(self, returns: pd.Series, confidence_level: float) -> float:
        """Calculate VaR using historical simulation."""
        percentile = (1 - confidence_level) * 100
        var = np.percentile(returns, percentile)
        return abs(var)

    def _parametric_var(self, returns: pd.Series, confidence_level: float) -> float:
        """Calculate VaR using parametric method (assumes normal distribution)."""
        mean = returns.mean()
        std = returns.std()
        z_score = stats.norm.ppf(1 - confidence_level)
        var = mean + z_score * std
        return abs(var)

    def _monte_carlo_var(
        self,
        returns: pd.Series,
        confidence_level: float,
        n_simulations: int = 10000
    ) -> float:
        """Calculate VaR using Monte Carlo simulation."""
        mean = returns.mean()
        std = returns.std()

        # Generate random returns
        simulated_returns = np.random.normal(mean, std, n_simulations)

        # Calculate VaR
        percentile = (1 - confidence_level) * 100
        var = np.percentile(simulated_returns, percentile)
        return abs(var)

    def calculate_expected_shortfall(
        self,
        returns: pd.Series,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR).

        Args:
            returns: Series of returns
            confidence_level: Confidence level

        Returns:
            Expected Shortfall value
        """
        if returns.empty:
            return 0.0

        try:
            var_threshold = self.calculate_value_at_risk(
                returns, confidence_level, 'historical')
            var_threshold = -var_threshold  # Convert to negative for threshold

            tail_returns = returns[returns <= var_threshold]

            if tail_returns.empty:
                return var_threshold

            expected_shortfall = tail_returns.mean()
            return abs(expected_shortfall)

        except Exception as e:
            logger.warning(f"Error calculating Expected Shortfall: {e}")
            return 0.0

    def calculate_win_rate(self, returns: pd.Series) -> float:
        """
        Calculate win rate (percentage of positive returns).

        Args:
            returns: Series of returns

        Returns:
            Win rate as decimal (0.0 to 1.0)
        """
        if returns.empty:
            return 0.0

        try:
            winning_periods = len(returns[returns > 0])
            total_periods = len(returns)
            return winning_periods / total_periods
        except Exception as e:
            logger.warning(f"Error calculating win rate: {e}")
            return 0.0

    def calculate_profit_factor(self, returns: pd.Series) -> float:
        """
        Calculate profit factor (gross profit / gross loss).

        Args:
            returns: Series of returns

        Returns:
            Profit factor
        """
        if returns.empty:
            return 0.0

        try:
            positive_returns = returns[returns > 0]
            negative_returns = returns[returns < 0]

            gross_profit = positive_returns.sum() if not positive_returns.empty else 0
            gross_loss = abs(negative_returns.sum()
                             ) if not negative_returns.empty else 0

            if gross_loss == 0:
                return float('inf') if gross_profit > 0 else 0.0

            return gross_profit / gross_loss

        except Exception as e:
            logger.warning(f"Error calculating profit factor: {e}")
            return 0.0

    def calculate_kelly_criterion(
        self,
        returns: pd.Series,
        risk_free_rate: float = 0.05
    ) -> float:
        """
        Calculate Kelly Criterion for optimal position sizing.

        Args:
            returns: Series of returns
            risk_free_rate: Risk-free rate

        Returns:
            Kelly fraction (0.0 to 1.0)
        """
        if returns.empty:
            return 0.0

        try:
            excess_returns = returns - \
                (risk_free_rate / self.trading_days_per_year)

            if excess_returns.var() == 0:
                return 0.0

            kelly_fraction = excess_returns.mean() / excess_returns.var()

            # Cap at 100% and ensure non-negative
            return max(0.0, min(1.0, kelly_fraction))

        except Exception as e:
            logger.warning(f"Error calculating Kelly Criterion: {e}")
            return 0.0

    def calculate_omega_ratio(
        self,
        returns: pd.Series,
        threshold: float = 0.0
    ) -> float:
        """
        Calculate Omega ratio.

        Args:
            returns: Series of returns
            threshold: Threshold return (default 0%)

        Returns:
            Omega ratio
        """
        if returns.empty:
            return 0.0

        try:
            gains = returns[returns > threshold] - threshold
            losses = threshold - returns[returns <= threshold]

            total_gains = gains.sum() if not gains.empty else 0
            total_losses = losses.sum() if not losses.empty else 0

            if total_losses == 0:
                return float('inf') if total_gains > 0 else 1.0

            return total_gains / total_losses

        except Exception as e:
            logger.warning(f"Error calculating Omega ratio: {e}")
            return 0.0

    def calculate_tail_ratio(self, returns: pd.Series) -> float:
        """
        Calculate tail ratio (95th percentile / 5th percentile).

        Args:
            returns: Series of returns

        Returns:
            Tail ratio
        """
        if returns.empty:
            return 0.0

        try:
            p95 = np.percentile(returns, 95)
            p5 = np.percentile(returns, 5)

            if p5 == 0:
                return float('inf') if p95 > 0 else 0.0

            return abs(p95 / p5)

        except Exception as e:
            logger.warning(f"Error calculating tail ratio: {e}")
            return 0.0

    def calculate_skewness(self, returns: pd.Series) -> float:
        """
        Calculate skewness of returns.

        Args:
            returns: Series of returns

        Returns:
            Skewness value
        """
        if returns.empty or len(returns) < 3:
            return 0.0

        try:
            return stats.skew(returns)
        except Exception as e:
            logger.warning(f"Error calculating skewness: {e}")
            return 0.0

    def calculate_kurtosis(self, returns: pd.Series) -> float:
        """
        Calculate kurtosis of returns.

        Args:
            returns: Series of returns

        Returns:
            Kurtosis value
        """
        if returns.empty or len(returns) < 4:
            return 0.0

        try:
            return stats.kurtosis(returns)
        except Exception as e:
            logger.warning(f"Error calculating kurtosis: {e}")
            return 0.0

    def calculate_information_ratio(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> float:
        """
        Calculate Information Ratio.

        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns

        Returns:
            Information ratio
        """
        try:
            # Align the series
            aligned_data = pd.DataFrame({
                'portfolio': returns,
                'benchmark': benchmark_returns
            }).dropna()

            if aligned_data.empty:
                return 0.0

            excess_returns = aligned_data['portfolio'] - \
                aligned_data['benchmark']

            if excess_returns.std() == 0:
                return 0.0

            information_ratio = excess_returns.mean() / excess_returns.std() * \
                np.sqrt(self.trading_days_per_year)
            return information_ratio

        except Exception as e:
            logger.warning(f"Error calculating Information Ratio: {e}")
            return 0.0

    def calculate_treynor_ratio(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series,
        risk_free_rate: float = 0.05
    ) -> float:
        """
        Calculate Treynor Ratio.

        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns
            risk_free_rate: Risk-free rate

        Returns:
            Treynor ratio
        """
        try:
            # Calculate beta
            aligned_data = pd.DataFrame({
                'portfolio': returns,
                'benchmark': benchmark_returns
            }).dropna()

            if aligned_data.empty:
                return 0.0

            covariance = np.cov(
                aligned_data['portfolio'], aligned_data['benchmark'])[0, 1]
            benchmark_variance = np.var(aligned_data['benchmark'])

            if benchmark_variance == 0:
                return 0.0

            beta = covariance / benchmark_variance

            if beta == 0:
                return 0.0

            # Calculate Treynor ratio
            excess_return = returns.mean() * self.trading_days_per_year - risk_free_rate
            treynor_ratio = excess_return / beta

            return treynor_ratio

        except Exception as e:
            logger.warning(f"Error calculating Treynor Ratio: {e}")
            return 0.0

    def calculate_comprehensive_metrics(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series = None,
        risk_free_rate: float = 0.05
    ) -> Dict[str, float]:
        """
        Calculate comprehensive set of risk metrics.

        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns (optional)
            risk_free_rate: Risk-free rate

        Returns:
            Dictionary of all risk metrics
        """
        metrics = {}

        # Basic return metrics
        if not returns.empty:
            metrics['total_return'] = (1 + returns).prod() - 1
            metrics['annualized_return'] = (
                1 + returns).prod() ** (self.trading_days_per_year / len(returns)) - 1
            metrics['volatility'] = returns.std(
            ) * np.sqrt(self.trading_days_per_year)

        # Risk-adjusted ratios
        metrics['sharpe_ratio'] = self.calculate_sharpe_ratio(
            returns, risk_free_rate)
        metrics['sortino_ratio'] = self.calculate_sortino_ratio(
            returns, risk_free_rate)
        metrics['calmar_ratio'] = self.calculate_calmar_ratio(returns)

        # Drawdown metrics
        metrics['max_drawdown'] = self.calculate_max_drawdown(returns)

        # VaR and Expected Shortfall
        for conf_level in self.confidence_levels:
            conf_pct = int(conf_level * 100)
            metrics[f'var_{conf_pct}'] = self.calculate_value_at_risk(
                returns, conf_level)
            metrics[f'expected_shortfall_{conf_pct}'] = self.calculate_expected_shortfall(
                returns, conf_level)

        # Win/Loss metrics
        metrics['win_rate'] = self.calculate_win_rate(returns)
        metrics['profit_factor'] = self.calculate_profit_factor(returns)

        # Distribution metrics
        metrics['skewness'] = self.calculate_skewness(returns)
        metrics['kurtosis'] = self.calculate_kurtosis(returns)
        metrics['tail_ratio'] = self.calculate_tail_ratio(returns)

        # Other metrics
        metrics['omega_ratio'] = self.calculate_omega_ratio(returns)
        metrics['kelly_criterion'] = self.calculate_kelly_criterion(
            returns, risk_free_rate)

        # Benchmark comparison metrics
        if benchmark_returns is not None:
            metrics['information_ratio'] = self.calculate_information_ratio(
                returns, benchmark_returns)
            metrics['treynor_ratio'] = self.calculate_treynor_ratio(
                returns, benchmark_returns, risk_free_rate)

        return metrics

