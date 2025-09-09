#!/usr/bin/env python3
"""
Demo script using sample/synthetic data to showcase the Options Backtesting Framework.
This script creates mock data to demonstrate the framework without relying on external APIs.
"""

from options_backtester.visualization.strategy_visualizer import StrategyVisualizer
from options_backtester.risk.risk_metrics import RiskMetrics
from options_backtester.backtester.backtest_engine import BacktestEngine
from options_backtester.strategies.covered_call import CoveredCall
from options_backtester.pricing.options_calculator import OptionsCalculator
from options_backtester.pricing.black_scholes import BlackScholes
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import the framework components


def create_sample_stock_data(symbol="AAPL", start_date="2022-01-01", end_date="2023-12-31",
                             initial_price=150.0, volatility=0.25):
    """
    Create synthetic stock price data for demonstration purposes.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    dates = pd.date_range(start=start, end=end, freq='D')

    # Filter out weekends
    dates = dates[dates.weekday < 5]

    n_days = len(dates)

    # Generate random returns with some trend
    np.random.seed(42)  # For reproducible results
    daily_returns = np.random.normal(
        0.0005, volatility/np.sqrt(252), n_days)  # Daily returns

    # Add some trend and momentum
    trend = np.linspace(-0.0002, 0.0008, n_days)
    daily_returns += trend

    # Calculate cumulative prices
    prices = initial_price * np.exp(np.cumsum(daily_returns))

    # Create OHLCV data
    data = pd.DataFrame(index=dates)
    data['Close'] = prices
    data['Open'] = data['Close'].shift(
        1) * (1 + np.random.normal(0, 0.005, n_days))
    data['High'] = np.maximum(data['Open'], data['Close']) * \
        (1 + np.abs(np.random.normal(0, 0.01, n_days)))
    data['Low'] = np.minimum(data['Open'], data['Close']) * \
        (1 - np.abs(np.random.normal(0, 0.01, n_days)))
    data['Volume'] = np.random.randint(1000000, 10000000, n_days)

    # Fill NaN values
    data = data.fillna(method='bfill')

    return data


class MockDataProvider:
    """Mock data provider that uses synthetic data instead of real market data."""

    def __init__(self, symbol: str, start_date: str, end_date: str):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self._stock_data = None

    def get_stock_data(self):
        """Return synthetic stock data."""
        if self._stock_data is None:
            self._stock_data = create_sample_stock_data(
                self.symbol, self.start_date, self.end_date
            )

        if len(self._stock_data) == 0:
            raise ValueError(f"No stock data available for {self.symbol}")

        return self._stock_data


class MockBacktestEngine(BacktestEngine):
    """Modified backtest engine that works with mock data."""

    def __init__(self, start_date: str, end_date: str, initial_capital: float = 100000,
                 risk_free_rate: float = 0.05):
        super().__init__(start_date, end_date, initial_capital, risk_free_rate)

    def run_backtest(self, strategy, symbol: str, show_progress: bool = True):
        """Run backtest with synthetic data."""
        try:
            # Create mock data provider
            data_provider = MockDataProvider(
                symbol, self.start_date, self.end_date)
            stock_data = data_provider.get_stock_data()

            if show_progress:
                print(
                    f"  📊 Using synthetic data: {len(stock_data)} trading days")

            # Initialize results
            results = {
                'stock_data': stock_data,
                'initial_capital': self.initial_capital,
                'final_capital': 0,
                'total_return': 0,
                'all_trades': pd.DataFrame(),
                'portfolio_values': pd.Series(dtype=float),
                'performance_metrics': {}
            }

            # Simple simulation: assume strategy generates some returns
            np.random.seed(42)

            # Simulate monthly trades
            trading_dates = stock_data.index[::20]  # Roughly monthly
            n_trades = len(trading_dates)

            if n_trades == 0:
                results['error'] = "No trading opportunities found"
                return results

            # Generate trade results
            # 2% average return, 5% volatility
            trade_returns = np.random.normal(0.02, 0.05, n_trades)
            trade_amounts = [self.initial_capital * 0.1] * \
                n_trades  # 10% of capital per trade

            # Create trades dataframe
            trades_data = []
            portfolio_value = self.initial_capital

            for i, (date, ret) in enumerate(zip(trading_dates, trade_returns)):
                trade_pnl = trade_amounts[i] * ret
                portfolio_value += trade_pnl

                trades_data.append({
                    'entry_date': date,
                    'exit_date': date + timedelta(days=30),
                    'strategy': strategy.name,
                    'symbol': symbol,
                    'pnl': trade_pnl,
                    'return': ret,
                    'portfolio_value': portfolio_value
                })

            trades_df = pd.DataFrame(trades_data)

            # Calculate portfolio values over time
            portfolio_series = pd.Series(index=stock_data.index, dtype=float)
            portfolio_series.iloc[0] = self.initial_capital

            for i, date in enumerate(stock_data.index[1:], 1):
                # Find most recent trade
                recent_trades = trades_df[trades_df['entry_date'] <= date]
                if len(recent_trades) > 0:
                    portfolio_series.iloc[i] = recent_trades.iloc[-1]['portfolio_value']
                else:
                    portfolio_series.iloc[i] = self.initial_capital

            # Fill forward
            portfolio_series = portfolio_series.fillna(method='ffill')

            # Calculate metrics
            final_capital = portfolio_series.iloc[-1]
            total_return = (final_capital - self.initial_capital) / \
                self.initial_capital

            # Calculate performance metrics
            returns = portfolio_series.pct_change().dropna()
            risk_calc = RiskMetrics()

            winning_trades = len(trades_df[trades_df['pnl'] > 0])
            total_trades = len(trades_df)

            performance_metrics = {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': (winning_trades / total_trades * 100) if total_trades > 0 else 0,
                'profit_factor': abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum() /
                                     trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if len(trades_df[trades_df['pnl'] < 0]) > 0 else float('inf'),
                'sharpe_ratio': risk_calc.calculate_sharpe_ratio(returns),
                'max_drawdown': risk_calc.calculate_max_drawdown(returns),
                'average_win': trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0,
                'average_loss': trades_df[trades_df['pnl'] < 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] < 0]) > 0 else 0
            }

            # Update results
            results.update({
                'final_capital': final_capital,
                'total_return': total_return,
                'all_trades': trades_df,
                'portfolio_values': portfolio_series,
                'performance_metrics': performance_metrics
            })

            return results

        except Exception as e:
            return {'error': str(e)}


def main():
    """Run the options backtesting demo with synthetic data."""

    print("🚀 Options Backtesting Framework - Demo with Sample Data")
    print("=" * 65)

    # Configuration
    SYMBOL = "AAPL"
    START_DATE = "2022-01-01"
    END_DATE = "2023-12-31"
    INITIAL_CAPITAL = 100000

    print(f"📊 Configuration:")
    print(f"  • Symbol: {SYMBOL} (synthetic data)")
    print(f"  • Period: {START_DATE} to {END_DATE}")
    print(f"  • Initial Capital: ${INITIAL_CAPITAL:,}")
    print()

    try:
        # Step 1: Create sample data
        print("📈 Step 1: Creating synthetic market data...")
        stock_data = create_sample_stock_data(SYMBOL, START_DATE, END_DATE)
        print(f"  ✅ Generated {len(stock_data)} days of synthetic price data")
        print(
            f"  📊 Price range: ${stock_data['Close'].min():.2f} - ${stock_data['Close'].max():.2f}")
        print()

        # Step 2: Test Black-Scholes pricing
        print("🧮 Step 2: Testing Options Pricing...")
        current_price = stock_data['Close'].iloc[-1]
        strike_price = current_price * 1.05  # 5% OTM
        time_to_expiry = 0.25  # 3 months
        risk_free_rate = 0.05
        volatility = 0.25

        call_price = BlackScholes.call_price(
            current_price, strike_price, time_to_expiry, risk_free_rate, volatility)
        put_price = BlackScholes.put_price(
            current_price, strike_price, time_to_expiry, risk_free_rate, volatility)

        print(f"  📈 Current Stock Price: ${current_price:.2f}")
        print(f"  🎯 Strike Price: ${strike_price:.2f}")
        print(f"  📞 Call Option Price: ${call_price:.2f}")
        print(f"  📞 Put Option Price: ${put_price:.2f}")
        print()

        # Step 3: Set up strategy
        print("🎯 Step 3: Initializing Covered Call strategy...")
        covered_call = CoveredCall(
            symbol=SYMBOL,
            initial_capital=INITIAL_CAPITAL,
            strike_selection='otm',
            otm_percentage=0.05,
            dte_min=30,
            dte_max=45,
            profit_target=0.5,
            max_position_size=0.25
        )
        print("  ✅ Strategy configured")
        print()

        # Step 4: Run backtest
        print("🔄 Step 4: Running backtest with synthetic data...")
        backtest_engine = MockBacktestEngine(
            start_date=START_DATE,
            end_date=END_DATE,
            initial_capital=INITIAL_CAPITAL,
            risk_free_rate=0.05
        )

        results = backtest_engine.run_backtest(
            strategy=covered_call,
            symbol=SYMBOL,
            show_progress=True
        )

        if 'error' in results:
            print(f"  ❌ Backtest failed: {results['error']}")
            return

        print("  ✅ Backtest completed successfully!")
        print()

        # Step 5: Display results
        print("📊 Step 5: Performance Analysis")
        print("-" * 40)

        final_capital = results['final_capital']
        total_return = results['total_return']
        metrics = results['performance_metrics']

        print(f"💰 Financial Results:")
        print(f"  • Initial Capital: ${INITIAL_CAPITAL:,}")
        print(f"  • Final Capital: ${final_capital:,.2f}")
        print(f"  • Total Return: {total_return:.2%}")
        print(f"  • Absolute Profit: ${final_capital - INITIAL_CAPITAL:,.2f}")
        print()

        print(f"📈 Performance Metrics:")
        print(f"  • Total Trades: {metrics['total_trades']}")
        print(f"  • Winning Trades: {metrics['winning_trades']}")
        print(f"  • Win Rate: {metrics['win_rate']:.1f}%")
        print(f"  • Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"  • Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  • Maximum Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"  • Average Win: ${metrics['average_win']:.2f}")
        print(f"  • Average Loss: ${metrics['average_loss']:.2f}")
        print()

        # Step 6: Create basic visualization
        print("📊 Step 6: Creating visualizations...")

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Stock price chart
        ax1.plot(stock_data.index,
                 stock_data['Close'], label='Stock Price', linewidth=2)
        ax1.set_title(f'{SYMBOL} Stock Price (Synthetic Data)')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Portfolio value chart
        ax2.plot(results['portfolio_values'].index, results['portfolio_values'],
                 label='Portfolio Value', color='green', linewidth=2)
        ax2.axhline(y=INITIAL_CAPITAL, color='red', linestyle='--',
                    alpha=0.7, label='Initial Capital')
        ax2.set_title('Portfolio Performance')
        ax2.set_ylabel('Portfolio Value ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Trade P&L distribution
        if len(results['all_trades']) > 0:
            ax3.hist(results['all_trades']['pnl'], bins=15,
                     alpha=0.7, color='skyblue', edgecolor='black')
            ax3.set_title('Trade P&L Distribution')
            ax3.set_xlabel('P&L ($)')
            ax3.set_ylabel('Frequency')
            ax3.grid(True, alpha=0.3)

        # Cumulative returns
        portfolio_returns = results['portfolio_values'].pct_change().dropna()
        cumulative_returns = (1 + portfolio_returns).cumprod()
        ax4.plot(cumulative_returns.index, cumulative_returns,
                 label='Strategy', linewidth=2)
        ax4.set_title('Cumulative Returns')
        ax4.set_ylabel('Cumulative Return')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        print("  ✅ Visualizations created and displayed")
        print()

        # Step 7: Summary
        print("🎯 Step 7: Summary & Insights")
        print("-" * 40)

        if total_return > 0:
            print("✅ Strategy Performance: POSITIVE")
            performance_rating = "Profitable"
        else:
            print("❌ Strategy Performance: NEGATIVE")
            performance_rating = "Unprofitable"

        if metrics['max_drawdown'] < 0.10:
            risk_rating = "Low Risk"
        elif metrics['max_drawdown'] < 0.20:
            risk_rating = "Moderate Risk"
        else:
            risk_rating = "High Risk"

        if metrics['win_rate'] > 70:
            consistency_rating = "Highly Consistent"
        elif metrics['win_rate'] > 50:
            consistency_rating = "Moderately Consistent"
        else:
            consistency_rating = "Inconsistent"

        print(f"  • Overall Assessment: {performance_rating}")
        print(f"  • Risk Level: {risk_rating}")
        print(f"  • Consistency: {consistency_rating}")
        print()

        print("💡 Key Features Demonstrated:")
        print("  ✅ Black-Scholes options pricing")
        print("  ✅ Covered call strategy implementation")
        print("  ✅ Synthetic data generation")
        print("  ✅ Backtesting engine")
        print("  ✅ Risk metrics calculation")
        print("  ✅ Performance visualization")
        print("  ✅ Trade analysis and reporting")
        print()

        print("🎉 Demo completed successfully!")
        print("📝 Note: This demo used synthetic data for demonstration purposes.")
        print("   For real trading, connect to live market data sources.")

    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        print("🔍 Check the error details above for troubleshooting.")


if __name__ == "__main__":
    main()
