"""
Performance analysis and metrics calculation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for options trading strategies.
    """

    def __init__(self):
        """Initialize performance analyzer."""
        self.risk_free_rate = 0.05  # Default risk-free rate
        self.trading_days_per_year = 252

    def set_risk_free_rate(self, rate: float):
        """Set the risk-free rate for calculations."""
        self.risk_free_rate = rate

    def calculate_basic_metrics(self, returns: pd.Series) -> Dict[str, float]:
        """
        Calculate basic performance metrics.

        Args:
            returns: Series of daily returns

        Returns:
            Dictionary of basic metrics
        """
        if returns.empty or len(returns) < 2:
            return self._empty_metrics()

        try:
            # Remove any infinite or NaN values
            clean_returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

            if clean_returns.empty:
                return self._empty_metrics()

            # Basic statistics
            total_return = (1 + clean_returns).prod() - 1
            annualized_return = (
                1 + total_return) ** (self.trading_days_per_year / len(clean_returns)) - 1
            volatility = clean_returns.std() * np.sqrt(self.trading_days_per_year)

            # Risk-adjusted metrics
            excess_returns = clean_returns - \
                (self.risk_free_rate / self.trading_days_per_year)
            sharpe_ratio = excess_returns.mean() / clean_returns.std() * \
                np.sqrt(
                    self.trading_days_per_year) if clean_returns.std() != 0 else 0

            # Downside metrics
            downside_returns = clean_returns[clean_returns < 0]
            downside_deviation = downside_returns.std(
            ) * np.sqrt(self.trading_days_per_year) if not downside_returns.empty else 0
            sortino_ratio = excess_returns.mean() / downside_deviation * \
                np.sqrt(self.trading_days_per_year) if downside_deviation != 0 else 0

            # Drawdown metrics
            cumulative_returns = (1 + clean_returns).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            max_drawdown = drawdown.min()

            # Calculate average drawdown duration
            drawdown_periods = self._calculate_drawdown_periods(drawdown)
            avg_drawdown_duration = np.mean(
                [period['duration'] for period in drawdown_periods]) if drawdown_periods else 0

            # Win/Loss metrics
            winning_days = len(clean_returns[clean_returns > 0])
            losing_days = len(clean_returns[clean_returns < 0])
            win_rate = winning_days / \
                len(clean_returns) if len(clean_returns) > 0 else 0

            avg_win = clean_returns[clean_returns >
                                    0].mean() if winning_days > 0 else 0
            avg_loss = clean_returns[clean_returns <
                                     0].mean() if losing_days > 0 else 0
            profit_factor = abs(avg_win * winning_days / (avg_loss * losing_days)
                                ) if avg_loss != 0 and losing_days > 0 else float('inf')

            # Skewness and Kurtosis
            skewness = stats.skew(clean_returns)
            kurtosis = stats.kurtosis(clean_returns)

            # Value at Risk
            var_95 = np.percentile(clean_returns, 5)
            var_99 = np.percentile(clean_returns, 1)

            # Expected Shortfall (Conditional VaR)
            es_95 = clean_returns[clean_returns <= var_95].mean() if any(
                clean_returns <= var_95) else 0
            es_99 = clean_returns[clean_returns <= var_99].mean() if any(
                clean_returns <= var_99) else 0

            return {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'max_drawdown': abs(max_drawdown),
                'avg_drawdown_duration': avg_drawdown_duration,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'skewness': skewness,
                'kurtosis': kurtosis,
                'var_95': var_95,
                'var_99': var_99,
                'expected_shortfall_95': es_95,
                'expected_shortfall_99': es_99,
                'total_trades': len(clean_returns),
                'winning_trades': winning_days,
                'losing_trades': losing_days
            }

        except Exception as e:
            logger.error(f"Error calculating basic metrics: {e}")
            return self._empty_metrics()

    def calculate_trade_metrics(self, trades_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate trade-level performance metrics.

        Args:
            trades_df: DataFrame with trade data including 'pnl' column

        Returns:
            Dictionary of trade metrics
        """
        if trades_df.empty or 'pnl' not in trades_df.columns:
            return self._empty_trade_metrics()

        try:
            pnls = trades_df['pnl'].dropna()

            if pnls.empty:
                return self._empty_trade_metrics()

            # Basic trade statistics
            total_trades = len(pnls)
            winning_trades = len(pnls[pnls > 0])
            losing_trades = len(pnls[pnls < 0])
            breakeven_trades = len(pnls[pnls == 0])

            win_rate = winning_trades / total_trades if total_trades > 0 else 0

            # P&L statistics
            total_pnl = pnls.sum()
            avg_pnl = pnls.mean()
            median_pnl = pnls.median()

            # Win/Loss analysis
            winning_pnls = pnls[pnls > 0]
            losing_pnls = pnls[pnls < 0]

            avg_win = winning_pnls.mean() if not winning_pnls.empty else 0
            avg_loss = losing_pnls.mean() if not losing_pnls.empty else 0

            largest_win = winning_pnls.max() if not winning_pnls.empty else 0
            largest_loss = losing_pnls.min() if not losing_pnls.empty else 0

            # Profit factor
            gross_profit = winning_pnls.sum() if not winning_pnls.empty else 0
            gross_loss = abs(losing_pnls.sum()) if not losing_pnls.empty else 0
            profit_factor = gross_profit / \
                gross_loss if gross_loss > 0 else float('inf')

            # Expectancy
            expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

            # Consecutive wins/losses
            consecutive_wins, consecutive_losses = self._calculate_consecutive_trades(
                pnls)

            # Trade duration analysis (if date columns available)
            if 'entry_date' in trades_df.columns and 'exit_date' in trades_df.columns:
                duration_analysis = self._analyze_trade_duration(trades_df)
            else:
                duration_analysis = {}

            # Risk-reward ratios
            if avg_loss != 0:
                avg_risk_reward_ratio = abs(avg_win / avg_loss)
            else:
                avg_risk_reward_ratio = float('inf')

            return {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'breakeven_trades': breakeven_trades,
                'win_rate': win_rate,
                'total_pnl': total_pnl,
                'avg_pnl': avg_pnl,
                'median_pnl': median_pnl,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'largest_win': largest_win,
                'largest_loss': largest_loss,
                'profit_factor': profit_factor,
                'expectancy': expectancy,
                'max_consecutive_wins': consecutive_wins,
                'max_consecutive_losses': consecutive_losses,
                'avg_risk_reward_ratio': avg_risk_reward_ratio,
                **duration_analysis
            }

        except Exception as e:
            logger.error(f"Error calculating trade metrics: {e}")
            return self._empty_trade_metrics()

    def calculate_options_specific_metrics(self, trades_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate options-specific performance metrics.

        Args:
            trades_df: DataFrame with options trade data

        Returns:
            Dictionary of options-specific metrics
        """
        if trades_df.empty:
            return {}

        try:
            metrics = {}

            # Analyze by option type if available
            if 'option_type' in trades_df.columns:
                for option_type in trades_df['option_type'].unique():
                    if pd.isna(option_type):
                        continue

                    type_trades = trades_df[trades_df['option_type']
                                            == option_type]
                    type_pnl = type_trades['pnl'].sum(
                    ) if 'pnl' in type_trades.columns else 0

                    metrics[f'{option_type}_total_pnl'] = type_pnl
                    metrics[f'{option_type}_trade_count'] = len(type_trades)

                    if len(type_trades) > 0 and 'pnl' in type_trades.columns:
                        metrics[f'{option_type}_win_rate'] = len(
                            type_trades[type_trades['pnl'] > 0]) / len(type_trades)

            # Analyze by strategy if available
            if 'strategy_name' in trades_df.columns:
                strategy_performance = {}
                for strategy in trades_df['strategy_name'].unique():
                    if pd.isna(strategy):
                        continue

                    strategy_trades = trades_df[trades_df['strategy_name'] == strategy]
                    if 'pnl' in strategy_trades.columns:
                        strategy_pnl = strategy_trades['pnl'].sum()
                        strategy_performance[strategy] = strategy_pnl

                metrics['strategy_performance'] = strategy_performance

            # Time decay analysis (if theta data available)
            if 'theta' in trades_df.columns:
                theta_data = trades_df['theta'].dropna()
                if not theta_data.empty:
                    metrics['avg_theta_exposure'] = theta_data.mean()
                    metrics['total_theta_decay'] = theta_data.sum()

            # Volatility analysis (if vega data available)
            if 'vega' in trades_df.columns:
                vega_data = trades_df['vega'].dropna()
                if not vega_data.empty:
                    metrics['avg_vega_exposure'] = vega_data.mean()
                    metrics['total_vega_exposure'] = vega_data.sum()

            # Delta analysis (if delta data available)
            if 'delta' in trades_df.columns:
                delta_data = trades_df['delta'].dropna()
                if not delta_data.empty:
                    metrics['avg_delta_exposure'] = delta_data.mean()
                    metrics['delta_neutrality'] = abs(
                        delta_data.mean())  # Closer to 0 is more neutral

            # Expiration analysis
            if 'expiration' in trades_df.columns and 'entry_date' in trades_df.columns:
                trades_with_dates = trades_df.dropna(
                    subset=['expiration', 'entry_date'])
                if not trades_with_dates.empty:
                    trades_with_dates['days_to_expiry'] = (
                        pd.to_datetime(trades_with_dates['expiration']) -
                        pd.to_datetime(trades_with_dates['entry_date'])
                    ).dt.days

                    metrics['avg_days_to_expiry'] = trades_with_dates['days_to_expiry'].mean()
                    metrics['min_days_to_expiry'] = trades_with_dates['days_to_expiry'].min()
                    metrics['max_days_to_expiry'] = trades_with_dates['days_to_expiry'].max()

            return metrics

        except Exception as e:
            logger.error(f"Error calculating options-specific metrics: {e}")
            return {}

    def calculate_benchmark_comparison(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> Dict[str, float]:
        """
        Compare strategy performance against a benchmark.

        Args:
            strategy_returns: Strategy daily returns
            benchmark_returns: Benchmark daily returns

        Returns:
            Dictionary of comparison metrics
        """
        try:
            # Align the series
            aligned_data = pd.DataFrame({
                'strategy': strategy_returns,
                'benchmark': benchmark_returns
            }).dropna()

            if aligned_data.empty:
                return {}

            strategy_aligned = aligned_data['strategy']
            benchmark_aligned = aligned_data['benchmark']

            # Calculate basic metrics for both
            strategy_metrics = self.calculate_basic_metrics(strategy_aligned)
            benchmark_metrics = self.calculate_basic_metrics(benchmark_aligned)

            # Excess returns
            excess_returns = strategy_aligned - benchmark_aligned

            # Information ratio
            tracking_error = excess_returns.std() * np.sqrt(self.trading_days_per_year)
            information_ratio = excess_returns.mean() / excess_returns.std() * \
                np.sqrt(
                    self.trading_days_per_year) if excess_returns.std() != 0 else 0

            # Beta calculation
            covariance = np.cov(strategy_aligned, benchmark_aligned)[0, 1]
            benchmark_variance = np.var(benchmark_aligned)
            beta = covariance / benchmark_variance if benchmark_variance != 0 else 0

            # Alpha calculation
            alpha = strategy_metrics['annualized_return'] - (self.risk_free_rate + beta * (
                benchmark_metrics['annualized_return'] - self.risk_free_rate))

            # Correlation
            correlation = strategy_aligned.corr(benchmark_aligned)

            # Up/Down capture ratios
            up_periods = benchmark_aligned > 0
            down_periods = benchmark_aligned < 0

            up_capture = (strategy_aligned[up_periods].mean(
            ) / benchmark_aligned[up_periods].mean()) if benchmark_aligned[up_periods].mean() != 0 else 0
            down_capture = (strategy_aligned[down_periods].mean(
            ) / benchmark_aligned[down_periods].mean()) if benchmark_aligned[down_periods].mean() != 0 else 0

            return {
                'alpha': alpha,
                'beta': beta,
                'correlation': correlation,
                'information_ratio': information_ratio,
                'tracking_error': tracking_error,
                'excess_return': strategy_metrics['annualized_return'] - benchmark_metrics['annualized_return'],
                'up_capture_ratio': up_capture,
                'down_capture_ratio': down_capture,
                'strategy_sharpe': strategy_metrics['sharpe_ratio'],
                'benchmark_sharpe': benchmark_metrics['sharpe_ratio'],
                'strategy_volatility': strategy_metrics['volatility'],
                'benchmark_volatility': benchmark_metrics['volatility']
            }

        except Exception as e:
            logger.error(f"Error calculating benchmark comparison: {e}")
            return {}

    def generate_performance_report(
        self,
        returns: pd.Series,
        trades_df: pd.DataFrame = None,
        benchmark_returns: pd.Series = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive performance report.

        Args:
            returns: Strategy returns
            trades_df: Trade-level data (optional)
            benchmark_returns: Benchmark returns for comparison (optional)

        Returns:
            Comprehensive performance report
        """
        report = {}

        # Basic metrics
        report['basic_metrics'] = self.calculate_basic_metrics(returns)

        # Trade metrics
        if trades_df is not None and not trades_df.empty:
            report['trade_metrics'] = self.calculate_trade_metrics(trades_df)
            report['options_metrics'] = self.calculate_options_specific_metrics(
                trades_df)

        # Benchmark comparison
        if benchmark_returns is not None:
            report['benchmark_comparison'] = self.calculate_benchmark_comparison(
                returns, benchmark_returns)

        # Risk analysis
        report['risk_analysis'] = self._calculate_risk_analysis(returns)

        # Performance attribution
        if trades_df is not None and not trades_df.empty:
            report['performance_attribution'] = self._calculate_performance_attribution(
                trades_df)

        return report

    def _calculate_drawdown_periods(self, drawdown_series: pd.Series) -> List[Dict]:
        """Calculate drawdown periods and their characteristics."""
        periods = []
        in_drawdown = False
        start_idx = None

        for i, dd in enumerate(drawdown_series):
            if dd < 0 and not in_drawdown:
                # Start of drawdown
                in_drawdown = True
                start_idx = i
            elif dd >= 0 and in_drawdown:
                # End of drawdown
                in_drawdown = False
                if start_idx is not None:
                    period_dd = drawdown_series.iloc[start_idx:i]
                    periods.append({
                        'start_idx': start_idx,
                        'end_idx': i - 1,
                        'duration': i - start_idx,
                        'max_drawdown': period_dd.min(),
                        'recovery_time': i - start_idx
                    })

        return periods

    def _calculate_consecutive_trades(self, pnls: pd.Series) -> Tuple[int, int]:
        """Calculate maximum consecutive wins and losses."""
        if pnls.empty:
            return 0, 0

        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_consecutive_wins = 0
        current_consecutive_losses = 0

        for pnl in pnls:
            if pnl > 0:
                current_consecutive_wins += 1
                current_consecutive_losses = 0
                max_consecutive_wins = max(
                    max_consecutive_wins, current_consecutive_wins)
            elif pnl < 0:
                current_consecutive_losses += 1
                current_consecutive_wins = 0
                max_consecutive_losses = max(
                    max_consecutive_losses, current_consecutive_losses)
            else:
                current_consecutive_wins = 0
                current_consecutive_losses = 0

        return max_consecutive_wins, max_consecutive_losses

    def _analyze_trade_duration(self, trades_df: pd.DataFrame) -> Dict[str, float]:
        """Analyze trade duration statistics."""
        try:
            trades_with_dates = trades_df.dropna(
                subset=['entry_date', 'exit_date'])

            if trades_with_dates.empty:
                return {}

            trades_with_dates['duration'] = (
                pd.to_datetime(trades_with_dates['exit_date']) -
                pd.to_datetime(trades_with_dates['entry_date'])
            ).dt.days

            durations = trades_with_dates['duration']

            return {
                'avg_trade_duration': durations.mean(),
                'median_trade_duration': durations.median(),
                'min_trade_duration': durations.min(),
                'max_trade_duration': durations.max(),
                'std_trade_duration': durations.std()
            }

        except Exception as e:
            logger.warning(f"Error analyzing trade duration: {e}")
            return {}

    def _calculate_risk_analysis(self, returns: pd.Series) -> Dict[str, float]:
        """Calculate detailed risk analysis."""
        if returns.empty:
            return {}

        try:
            clean_returns = returns.dropna()

            # Tail risk measures
            var_95 = np.percentile(clean_returns, 5)
            var_99 = np.percentile(clean_returns, 1)
            var_90 = np.percentile(clean_returns, 10)

            # Maximum loss streaks
            cumulative = (1 + clean_returns).cumprod()
            peaks = cumulative.expanding().max()
            drawdown = (cumulative - peaks) / peaks

            # Calculate maximum drawdown duration
            dd_periods = self._calculate_drawdown_periods(drawdown)
            max_dd_duration = max([p['duration']
                                  for p in dd_periods]) if dd_periods else 0

            # Volatility clustering (GARCH-like measure)
            squared_returns = clean_returns ** 2
            volatility_clustering = squared_returns.autocorr(lag=1)

            return {
                'var_90': var_90,
                'var_95': var_95,
                'var_99': var_99,
                'max_drawdown_duration': max_dd_duration,
                'volatility_clustering': volatility_clustering,
                'tail_ratio': abs(var_99 / var_95) if var_95 != 0 else 0,
                'downside_frequency': len(clean_returns[clean_returns < 0]) / len(clean_returns)
            }

        except Exception as e:
            logger.error(f"Error in risk analysis: {e}")
            return {}

    def _calculate_performance_attribution(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate performance attribution by various factors."""
        attribution = {}

        try:
            if 'strategy_name' in trades_df.columns and 'pnl' in trades_df.columns:
                strategy_attribution = trades_df.groupby('strategy_name')['pnl'].agg([
                    'sum', 'mean', 'count', 'std'
                ]).to_dict('index')
                attribution['by_strategy'] = strategy_attribution

            if 'option_type' in trades_df.columns and 'pnl' in trades_df.columns:
                type_attribution = trades_df.groupby('option_type')['pnl'].agg([
                    'sum', 'mean', 'count'
                ]).to_dict('index')
                attribution['by_option_type'] = type_attribution

            # Monthly attribution if dates available
            if 'entry_date' in trades_df.columns and 'pnl' in trades_df.columns:
                trades_df['entry_month'] = pd.to_datetime(
                    trades_df['entry_date']).dt.to_period('M')
                monthly_attribution = trades_df.groupby(
                    'entry_month')['pnl'].sum().to_dict()
                attribution['by_month'] = {
                    str(k): v for k, v in monthly_attribution.items()}

        except Exception as e:
            logger.warning(f"Error in performance attribution: {e}")

        return attribution

    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty metrics dictionary."""
        return {
            'total_return': 0.0,
            'annualized_return': 0.0,
            'volatility': 0.0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'max_drawdown': 0.0,
            'win_rate': 0.0,
            'profit_factor': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'skewness': 0.0,
            'kurtosis': 0.0,
            'var_95': 0.0,
            'var_99': 0.0,
            'expected_shortfall_95': 0.0,
            'expected_shortfall_99': 0.0
        }

    def _empty_trade_metrics(self) -> Dict[str, float]:
        """Return empty trade metrics dictionary."""
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0.0,
            'total_pnl': 0.0,
            'avg_pnl': 0.0,
            'profit_factor': 0.0,
            'expectancy': 0.0
        }

