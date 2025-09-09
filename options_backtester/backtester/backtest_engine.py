"""
Main backtesting engine for options strategies.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from tqdm import tqdm

from ..data.data_provider import DataProvider
from ..strategies.base_strategy import BaseStrategy
from ..pricing.options_calculator import OptionsCalculator
from .portfolio_manager import PortfolioManager
from .performance_analyzer import PerformanceAnalyzer

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Main backtesting engine for options strategies.
    """

    def __init__(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 100000.0,
        risk_free_rate: float = 0.05
    ):
        """
        Initialize the backtesting engine.

        Args:
            start_date: Start date for backtest in 'YYYY-MM-DD' format
            end_date: End date for backtest in 'YYYY-MM-DD' format
            initial_capital: Initial capital for backtesting
            risk_free_rate: Risk-free interest rate
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.initial_capital = initial_capital
        self.risk_free_rate = risk_free_rate

        # Core components
        self.data_provider = None
        self.options_calculator = OptionsCalculator(risk_free_rate)
        self.portfolio_manager = PortfolioManager(initial_capital)
        self.performance_analyzer = PerformanceAnalyzer()

        # Backtest results
        self.results = {}
        self.daily_portfolio_values = pd.DataFrame()
        self.trade_history = pd.DataFrame()

        # Configuration
        self.config = {
            'rebalance_frequency': 'weekly',  # daily, weekly, monthly
            'options_expiry_buffer': 7,       # Days before expiry to close positions
            # Maximum number of strategies to run simultaneously
            'max_concurrent_strategies': 3,
            'enable_early_exercise': False,    # Whether to simulate early exercise
            'enable_assignment': True,         # Whether to simulate assignment
            'slippage': 0.01,                 # Slippage as percentage of bid-ask spread
            'market_impact': 0.001,           # Market impact as percentage of price
        }

    def set_config(self, **kwargs):
        """Update configuration parameters."""
        self.config.update(kwargs)

    def add_data_provider(self, symbol: str) -> DataProvider:
        """Add data provider for a symbol."""
        self.data_provider = DataProvider(
            symbol=symbol,
            start_date=self.start_date.strftime('%Y-%m-%d'),
            end_date=self.end_date.strftime('%Y-%m-%d')
        )
        return self.data_provider

    def run_backtest(
        self,
        strategy: BaseStrategy,
        symbol: str,
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Run backtest for a single strategy.

        Args:
            strategy: Strategy to backtest
            symbol: Symbol to trade
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with backtest results
        """
        logger.info(f"Starting backtest for {strategy.name} on {symbol}")

        # Initialize data provider if not already done
        if self.data_provider is None or self.data_provider.symbol != symbol:
            self.add_data_provider(symbol)

        # Fetch market data
        try:
            stock_data = self.data_provider.get_stock_data()
            if stock_data.empty:
                raise ValueError(f"No stock data available for {symbol}")

            logger.info(f"Loaded {len(stock_data)} days of stock data")

        except Exception as e:
            logger.error(f"Error loading stock data: {e}")
            return {'error': str(e)}

        # Reset strategy state
        strategy.reset()

        # Initialize tracking variables
        portfolio_values = []
        trade_records = []
        daily_metrics = []

        # Generate trading dates
        trading_dates = self._generate_trading_dates(stock_data.index)

        # Progress bar setup
        if show_progress:
            pbar = tqdm(total=len(trading_dates),
                        desc=f"Backtesting {strategy.name}")

        try:
            for current_date in trading_dates:
                try:
                    # Update progress bar
                    if show_progress:
                        pbar.update(1)
                        pbar.set_postfix({
                            'Date': current_date.strftime('%Y-%m-%d'),
                            'Capital': f'${strategy.current_capital:,.0f}'
                        })

                    # Get market data up to current date
                    current_market_data = stock_data[stock_data.index <=
                                                     current_date]
                    if current_market_data.empty:
                        continue

                    # Simulate options data (in real implementation, this would come from data provider)
                    options_data = self._simulate_options_data(
                        current_market_data, current_date, symbol
                    )

                    if options_data.empty:
                        continue

                    # Check exit conditions for active trades
                    self._process_exit_conditions(
                        strategy, current_market_data, options_data, current_date
                    )

                    # Generate new signals
                    signal = strategy.generate_signals(
                        current_market_data, options_data, current_date
                    )

                    # Enter new trades if signal indicates
                    if signal['action'] == 'enter':
                        new_trade = strategy.enter_trade(
                            current_market_data, options_data, current_date, signal
                        )

                        if new_trade:
                            trade_records.append({
                                'trade_id': id(new_trade),
                                'strategy': strategy.name,
                                'entry_date': current_date,
                                'signal_strength': signal.get('strength', 0),
                                'signal_reason': signal.get('reason', ''),
                                'status': 'entered'
                            })

                    # Calculate current portfolio value
                    portfolio_value = self._calculate_portfolio_value(
                        strategy, current_market_data, options_data, current_date
                    )

                    # Record daily metrics
                    daily_metrics.append({
                        'date': current_date,
                        'portfolio_value': portfolio_value,
                        'cash': strategy.current_capital,
                        'active_trades': len(strategy.get_active_trades()),
                        'total_trades': len(strategy.trades)
                    })

                    portfolio_values.append({
                        'date': current_date,
                        'value': portfolio_value
                    })

                except Exception as e:
                    logger.warning(
                        f"Error processing date {current_date}: {e}")
                    continue

            # Close progress bar
            if show_progress:
                pbar.close()

            # Close any remaining open trades
            self._close_remaining_trades(strategy, stock_data, current_date)

            # Calculate final performance metrics
            performance_metrics = strategy.calculate_performance_metrics()

            # Create results summary
            results = {
                'strategy_name': strategy.name,
                'symbol': symbol,
                'start_date': self.start_date,
                'end_date': self.end_date,
                'initial_capital': self.initial_capital,
                'final_capital': strategy.current_capital,
                'total_return': (strategy.current_capital - self.initial_capital) / self.initial_capital,
                'performance_metrics': performance_metrics,
                'daily_metrics': pd.DataFrame(daily_metrics),
                'portfolio_values': pd.DataFrame(portfolio_values),
                'trade_records': pd.DataFrame(trade_records),
                'all_trades': strategy.export_trades_to_dataframe()
            }

            # Store results
            self.results[f"{strategy.name}_{symbol}"] = results

            logger.info(
                f"Backtest completed. Final capital: ${strategy.current_capital:,.2f}")
            logger.info(f"Total return: {results['total_return']:.2%}")

            return results

        except Exception as e:
            if show_progress:
                pbar.close()
            logger.error(f"Error during backtest: {e}")
            return {'error': str(e)}

    def run_multiple_strategies(
        self,
        strategies: List[BaseStrategy],
        symbols: List[str],
        parallel: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run backtest for multiple strategies and symbols.

        Args:
            strategies: List of strategies to test
            symbols: List of symbols to trade
            parallel: Whether to run strategies in parallel

        Returns:
            Dictionary with results for each strategy-symbol combination
        """
        all_results = {}

        if parallel and len(strategies) > 1:
            # Run strategies in parallel
            with ThreadPoolExecutor(max_workers=self.config['max_concurrent_strategies']) as executor:
                futures = {}

                for strategy in strategies:
                    for symbol in symbols:
                        future = executor.submit(
                            self.run_backtest, strategy, symbol, False)
                        futures[future] = (strategy.name, symbol)

                for future in as_completed(futures):
                    strategy_name, symbol = futures[future]
                    try:
                        result = future.result()
                        all_results[f"{strategy_name}_{symbol}"] = result
                    except Exception as e:
                        logger.error(
                            f"Error in {strategy_name} on {symbol}: {e}")
                        all_results[f"{strategy_name}_{symbol}"] = {
                            'error': str(e)}
        else:
            # Run strategies sequentially
            for strategy in strategies:
                for symbol in symbols:
                    result = self.run_backtest(strategy, symbol)
                    all_results[f"{strategy.name}_{symbol}"] = result

        return all_results

    def _generate_trading_dates(self, market_dates: pd.DatetimeIndex) -> List[datetime]:
        """Generate trading dates based on rebalance frequency."""
        trading_dates = []

        if self.config['rebalance_frequency'] == 'daily':
            trading_dates = market_dates.tolist()
        elif self.config['rebalance_frequency'] == 'weekly':
            # Trade on Fridays or last trading day of week
            for date in market_dates:
                if date.weekday() == 4:  # Friday
                    trading_dates.append(date)
        elif self.config['rebalance_frequency'] == 'monthly':
            # Trade on last trading day of month
            monthly_dates = market_dates.groupby(
                [market_dates.year, market_dates.month]).max()
            trading_dates = monthly_dates.tolist()

        return trading_dates

    def _simulate_options_data(
        self,
        stock_data: pd.DataFrame,
        current_date: datetime,
        symbol: str
    ) -> pd.DataFrame:
        """
        Simulate options data for backtesting.
        In a real implementation, this would fetch actual options data.
        """
        try:
            current_price = stock_data.loc[current_date, 'Close']

            # Calculate implied volatility from recent stock returns
            if len(stock_data) >= 30:
                recent_returns = stock_data['Close'].pct_change().tail(
                    30).dropna()
                implied_vol = recent_returns.std() * np.sqrt(252)
            else:
                implied_vol = 0.25  # Default volatility

            # Generate option strikes around current price
            strikes = []
            for pct in [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20]:
                strikes.append(round(current_price * (1 + pct), 0))

            # Generate expiration dates (monthly expirations)
            expirations = []
            for months_ahead in [1, 2, 3]:
                exp_date = current_date + timedelta(days=months_ahead * 30)
                # Adjust to third Friday of the month (simplified)
                exp_date = exp_date.replace(day=15)
                while exp_date.weekday() != 4:  # Friday
                    exp_date += timedelta(days=1)
                expirations.append(exp_date)

            # Create options data
            options_data = []

            for strike in strikes:
                for exp_date in expirations:
                    time_to_expiry = (exp_date - current_date).days / 365.25

                    if time_to_expiry <= 0:
                        continue

                    # Calculate theoretical prices using Black-Scholes
                    call_price = self.options_calculator.price_option(
                        underlying_price=current_price,
                        strike_price=strike,
                        expiration_date=exp_date,
                        volatility=implied_vol,
                        option_type='call',
                        current_date=current_date
                    )

                    put_price = self.options_calculator.price_option(
                        underlying_price=current_price,
                        strike_price=strike,
                        expiration_date=exp_date,
                        volatility=implied_vol,
                        option_type='put',
                        current_date=current_date
                    )

                    # Add some noise and bid-ask spread
                    spread_pct = 0.05  # 5% bid-ask spread

                    # Call option
                    call_mid = call_price['option_price']
                    call_spread = call_mid * spread_pct

                    options_data.append({
                        'symbol': symbol,
                        'type': 'call',
                        'strike': strike,
                        'expiration': exp_date.strftime('%Y-%m-%d'),
                        'lastPrice': call_mid,
                        'bid': call_mid - call_spread/2,
                        'ask': call_mid + call_spread/2,
                        'volume': np.random.randint(10, 1000),
                        'openInterest': np.random.randint(50, 5000),
                        'impliedVolatility': implied_vol,
                        'delta': call_price['delta'],
                        'gamma': call_price['gamma'],
                        'theta': call_price['theta'],
                        'vega': call_price['vega']
                    })

                    # Put option
                    put_mid = put_price['option_price']
                    put_spread = put_mid * spread_pct

                    options_data.append({
                        'symbol': symbol,
                        'type': 'put',
                        'strike': strike,
                        'expiration': exp_date.strftime('%Y-%m-%d'),
                        'lastPrice': put_mid,
                        'bid': put_mid - put_spread/2,
                        'ask': put_mid + put_spread/2,
                        'volume': np.random.randint(10, 1000),
                        'openInterest': np.random.randint(50, 5000),
                        'impliedVolatility': implied_vol,
                        'delta': put_price['delta'],
                        'gamma': put_price['gamma'],
                        'theta': put_price['theta'],
                        'vega': put_price['vega']
                    })

            return pd.DataFrame(options_data)

        except Exception as e:
            logger.warning(f"Error simulating options data: {e}")
            return pd.DataFrame()

    def _process_exit_conditions(
        self,
        strategy: BaseStrategy,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ):
        """Process exit conditions for active trades."""
        active_trades = strategy.get_active_trades().copy()

        for trade in active_trades:
            try:
                if strategy.exit_conditions_met(trade, market_data, options_data, current_date):
                    success = strategy.exit_trade(
                        trade, market_data, options_data, current_date)

                    if not success:
                        logger.warning(f"Failed to exit trade {id(trade)}")

            except Exception as e:
                logger.warning(
                    f"Error processing exit conditions for trade {id(trade)}: {e}")

    def _calculate_portfolio_value(
        self,
        strategy: BaseStrategy,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> float:
        """Calculate current portfolio value including open positions."""
        total_value = strategy.current_capital

        # Add value of open positions
        active_trades = strategy.get_active_trades()

        for trade in active_trades:
            try:
                trade_value = self._calculate_trade_value(
                    trade, market_data, options_data, current_date
                )
                total_value += trade_value

            except Exception as e:
                logger.warning(f"Error calculating trade value: {e}")

        return total_value

    def _calculate_trade_value(
        self,
        trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> float:
        """Calculate current value of a trade."""
        total_value = 0.0
        current_price = market_data.loc[current_date, 'Close']

        for position in trade.positions:
            try:
                if position.option_type == 'stock':
                    # Stock position value
                    position_value = position.quantity * current_price

                else:
                    # Option position value
                    option_data = options_data[
                        (options_data['type'] == position.option_type) &
                        (options_data['strike'] == position.strike) &
                        (pd.to_datetime(
                            options_data['expiration']) == position.expiration)
                    ]

                    if not option_data.empty:
                        if position.quantity > 0:  # Long position
                            current_option_price = option_data.iloc[0]['bid']
                        else:  # Short position
                            current_option_price = option_data.iloc[0]['ask']

                        position_value = position.quantity * current_option_price * 100
                    else:
                        # Calculate intrinsic value if option data not available
                        if position.option_type == 'call':
                            intrinsic = max(current_price - position.strike, 0)
                        else:
                            intrinsic = max(position.strike - current_price, 0)

                        position_value = position.quantity * intrinsic * 100

                total_value += position_value

            except Exception as e:
                logger.warning(f"Error calculating position value: {e}")

        return total_value

    def _close_remaining_trades(
        self,
        strategy: BaseStrategy,
        market_data: pd.DataFrame,
        final_date: datetime
    ):
        """Close any remaining open trades at the end of the backtest."""
        active_trades = strategy.get_active_trades().copy()

        for trade in active_trades:
            try:
                # Create dummy options data for final exit
                options_data = self._simulate_options_data(
                    market_data, final_date, strategy.symbol
                )

                strategy.exit_trade(trade, market_data,
                                    options_data, final_date)

            except Exception as e:
                logger.warning(f"Error closing final trade {id(trade)}: {e}")

    def get_results_summary(self) -> pd.DataFrame:
        """Get summary of all backtest results."""
        if not self.results:
            return pd.DataFrame()

        summary_data = []

        for key, result in self.results.items():
            if 'error' in result:
                continue

            metrics = result['performance_metrics']

            summary_data.append({
                'strategy': result['strategy_name'],
                'symbol': result['symbol'],
                'total_return': result['total_return'],
                'total_trades': metrics['total_trades'],
                'win_rate': metrics['win_rate'],
                'profit_factor': metrics['profit_factor'],
                'max_drawdown': metrics['max_drawdown'],
                'sharpe_ratio': metrics['sharpe_ratio'],
                'final_capital': result['final_capital']
            })

        return pd.DataFrame(summary_data)

    def export_results(self, filepath: str, format: str = 'csv'):
        """Export backtest results to file."""
        summary = self.get_results_summary()

        if format.lower() == 'csv':
            summary.to_csv(filepath, index=False)
        elif format.lower() == 'excel':
            with pd.ExcelWriter(filepath) as writer:
                summary.to_excel(writer, sheet_name='Summary', index=False)

                # Add detailed results for each strategy
                for key, result in self.results.items():
                    if 'error' in result:
                        continue

                    sheet_name = key[:31]  # Excel sheet name limit
                    result['all_trades'].to_excel(
                        writer, sheet_name=sheet_name, index=False)

        logger.info(f"Results exported to {filepath}")

    def compare_strategies(self, metrics: List[str] = None) -> pd.DataFrame:
        """Compare strategies across multiple metrics."""
        if metrics is None:
            metrics = ['total_return', 'win_rate',
                       'profit_factor', 'max_drawdown', 'sharpe_ratio']

        summary = self.get_results_summary()

        if summary.empty:
            return pd.DataFrame()

        # Pivot table for comparison
        comparison = summary.pivot_table(
            index='strategy',
            columns='symbol',
            values=metrics,
            aggfunc='mean'
        )

        return comparison

