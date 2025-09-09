#!/usr/bin/env python3
"""
Simple example demonstrating the Options Backtesting Framework.

This script shows basic usage of the framework to backtest a covered call strategy.
"""

from options_backtester.visualization import StrategyVisualizer
from options_backtester.backtester import BacktestEngine
from options_backtester.strategies import CoveredCall
from options_backtester.data import DataProvider
import warnings
warnings.filterwarnings('ignore')


def main():
    """Run a simple covered call backtest example."""

    print("🚀 Options Backtesting Framework - Simple Example")
    print("=" * 60)

    # Configuration
    SYMBOL = "AAPL"
    START_DATE = "2022-01-01"
    END_DATE = "2023-12-31"
    INITIAL_CAPITAL = 100000

    print(f"📊 Configuration:")
    print(f"  • Symbol: {SYMBOL}")
    print(f"  • Period: {START_DATE} to {END_DATE}")
    print(f"  • Initial Capital: ${INITIAL_CAPITAL:,}")
    print()

    try:
        # Step 1: Initialize data provider
        print("📈 Step 1: Fetching market data...")
        data_provider = DataProvider(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE
        )

        stock_data = data_provider.get_stock_data()
        print(f"  ✅ Loaded {len(stock_data)} days of data")

        # Step 2: Set up strategy
        print("\n🎯 Step 2: Initializing Covered Call strategy...")
        covered_call = CoveredCall(
            symbol=SYMBOL,
            initial_capital=INITIAL_CAPITAL,
            strike_selection='otm',
            otm_percentage=0.05,  # 5% out of the money
            dte_min=30,           # Minimum 30 days to expiration
            dte_max=45,           # Maximum 45 days to expiration
            profit_target=0.5,    # 50% profit target
            max_position_size=0.25  # Max 25% of capital per trade
        )
        print("  ✅ Strategy configured")

        # Step 3: Run backtest
        print("\n🔄 Step 3: Running backtest...")
        backtest_engine = BacktestEngine(
            start_date=START_DATE,
            end_date=END_DATE,
            initial_capital=INITIAL_CAPITAL,
            risk_free_rate=0.05
        )

        # Configure realistic trading conditions
        backtest_engine.set_config(
            rebalance_frequency='weekly',
            slippage=0.01,
            market_impact=0.001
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

        # Step 4: Analyze results
        print("\n📊 Step 4: Performance Analysis")
        print("-" * 40)

        final_capital = results['final_capital']
        total_return = results['total_return']
        metrics = results['performance_metrics']

        print(f"💰 Financial Results:")
        print(f"  • Initial Capital: ${INITIAL_CAPITAL:,}")
        print(f"  • Final Capital: ${final_capital:,.2f}")
        print(f"  • Total Return: {total_return:.2%}")
        print(f"  • Absolute Profit: ${final_capital - INITIAL_CAPITAL:,.2f}")

        print(f"\n📈 Performance Metrics:")
        print(f"  • Total Trades: {metrics['total_trades']}")
        print(f"  • Winning Trades: {metrics['winning_trades']}")
        print(f"  • Win Rate: {metrics['win_rate']:.1f}%")
        print(f"  • Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"  • Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  • Maximum Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"  • Average Win: ${metrics['average_win']:.2f}")
        print(f"  • Average Loss: ${metrics['average_loss']:.2f}")

        # Step 5: Create visualization
        print(f"\n📊 Step 5: Creating visualizations...")
        visualizer = StrategyVisualizer()

        # Create performance plot
        performance_fig = visualizer.plot_strategy_performance(
            results=results,
            benchmark_data=stock_data
        )

        print("  ✅ Performance chart created")

        # Create trade analysis if we have trades
        all_trades = results.get('all_trades', None)
        if all_trades is not None and not all_trades.empty:
            trade_fig = visualizer.plot_trade_analysis(all_trades)
            print("  ✅ Trade analysis chart created")

        # Step 6: Summary and recommendations
        print(f"\n🎯 Step 6: Summary & Insights")
        print("-" * 40)

        if total_return > 0:
            print("✅ Strategy Performance: POSITIVE")
            performance_rating = "Profitable"
        else:
            print("❌ Strategy Performance: NEGATIVE")
            performance_rating = "Unprofitable"

        # Risk assessment
        if metrics['max_drawdown'] < 0.10:
            risk_rating = "Low Risk"
        elif metrics['max_drawdown'] < 0.20:
            risk_rating = "Moderate Risk"
        else:
            risk_rating = "High Risk"

        # Consistency assessment
        if metrics['win_rate'] > 70:
            consistency_rating = "Highly Consistent"
        elif metrics['win_rate'] > 50:
            consistency_rating = "Moderately Consistent"
        else:
            consistency_rating = "Inconsistent"

        print(f"  • Overall Assessment: {performance_rating}")
        print(f"  • Risk Level: {risk_rating}")
        print(f"  • Consistency: {consistency_rating}")

        # Recommendations
        print(f"\n💡 Recommendations:")
        if total_return > 0 and metrics['sharpe_ratio'] > 1.0:
            print("  • This strategy shows strong risk-adjusted returns")
            print("  • Consider increasing position size (with proper risk management)")
        elif total_return > 0:
            print("  • Strategy is profitable but could be optimized")
            print("  • Consider adjusting parameters or adding risk controls")
        else:
            print("  • Strategy underperformed - requires significant optimization")
            print("  • Consider different market conditions or parameter adjustments")

        if metrics['max_drawdown'] > 0.15:
            print("  • High drawdown detected - implement stronger risk controls")

        if metrics['win_rate'] < 50:
            print("  • Low win rate - review entry/exit criteria")

        print(f"\n🎉 Analysis Complete!")
        print("📊 Charts have been displayed - check your screen!")
        print("📓 For more advanced features, see demo_notebook.ipynb")

        # Show plots
        import matplotlib.pyplot as plt
        plt.show()

    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        print("🔍 Please check your internet connection and try again")
        print("📖 For troubleshooting, see README.md")


if __name__ == "__main__":
    main()

