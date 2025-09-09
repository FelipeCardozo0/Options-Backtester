# Options Strategy Backtesting and Simulation Engine

A comprehensive Python-based platform for simulating, backtesting, and analyzing options trading strategies using historical data. This project combines quantitative finance concepts with robust software engineering practices to provide a professional-grade options trading research framework.

## 🚀 Features

### Core Capabilities

- **📈 Data Acquisition**: Historical stock prices and options data via yfinance API
- **⚡ Options Pricing**: Black-Scholes model with full Greeks calculations
- **🎯 Strategy Implementation**: Multiple pre-built options strategies
- **🔄 Backtesting Engine**: Realistic simulation with transaction costs and slippage
- **📊 Risk Management**: Comprehensive risk metrics and portfolio analysis
- **📱 Visualization**: Professional charts and interactive dashboards

### Implemented Strategies

1. **Covered Call** - Conservative income generation strategy
2. **Protective Put** - Downside protection for long positions
3. **Long Straddle** - Volatility-based strategy for large moves
4. **Iron Condor** - Range-bound strategy for low volatility environments

### Advanced Analytics

- **Greeks Calculation**: Delta, Gamma, Theta, Vega, Rho
- **Risk Metrics**: VaR, Expected Shortfall, Sharpe/Sortino ratios
- **Performance Attribution**: Strategy and time-based analysis
- **Monte Carlo Simulation**: Price path simulation and probability analysis

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository:**

```bash
git clone https://github.com/your-username/options-backtester.git
cd options-backtester
```

2. **Create a virtual environment:**

```bash
python -m venv options_env
source options_env/bin/activate  # On Windows: options_env\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Verify installation:**

```python
python -c "import options_backtester; print('✅ Installation successful!')"
```

## 🎯 Quick Start

### Basic Usage Example

```python
from options_backtester import *
from datetime import datetime

# 1. Set up data provider
data_provider = DataProvider(
    symbol="AAPL",
    start_date="2022-01-01",
    end_date="2023-12-31"
)

# 2. Get stock data
stock_data = data_provider.get_stock_data()

# 3. Initialize strategy
covered_call = CoveredCall(
    symbol="AAPL",
    initial_capital=100000,
    strike_selection='otm',
    otm_percentage=0.05
)

# 4. Run backtest
backtest_engine = BacktestEngine(
    start_date="2022-01-01",
    end_date="2023-12-31",
    initial_capital=100000
)

results = backtest_engine.run_backtest(covered_call, "AAPL")

# 5. Analyze results
print(f"Total Return: {results['total_return']:.2%}")
print(f"Sharpe Ratio: {results['performance_metrics']['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {results['performance_metrics']['max_drawdown']:.2%}")
```

### Options Pricing Example

```python
from options_backtester.pricing import OptionsCalculator

# Initialize calculator
calc = OptionsCalculator(risk_free_rate=0.05)

# Price an option
result = calc.price_option(
    underlying_price=150.0,
    strike_price=155.0,
    expiration_date="2024-03-15",
    volatility=0.25,
    option_type='call'
)

print(f"Option Price: ${result['option_price']:.2f}")
print(f"Delta: {result['delta']:.3f}")
print(f"Gamma: {result['gamma']:.4f}")
print(f"Theta: ${result['theta']:.2f}/day")
print(f"Vega: ${result['vega']:.2f}")
```

## 📊 Demo Notebook

Explore the comprehensive demo notebook (`demo_notebook.ipynb`) which includes:

- Complete workflow demonstration
- Multiple strategy comparisons
- Advanced risk analysis
- Professional visualizations
- Monte Carlo simulations
- Greeks analysis and visualization

**To run the demo:**

```bash
jupyter notebook demo_notebook.ipynb
```

## 🏗️ Project Structure

```
options_backtester/
├── __init__.py                 # Main package initialization
├── data/                       # Data acquisition and management
│   ├── __init__.py
│   ├── data_provider.py        # Historical data fetching
│   ├── option_chain.py         # Options chain utilities
│   └── data_utils.py           # Data processing utilities
├── pricing/                    # Options pricing models
│   ├── __init__.py
│   ├── black_scholes.py        # Black-Scholes implementation
│   ├── greeks.py               # Greeks calculations
│   └── options_calculator.py   # Main pricing interface
├── strategies/                 # Trading strategies
│   ├── __init__.py
│   ├── base_strategy.py        # Abstract base class
│   ├── covered_call.py         # Covered call strategy
│   ├── protective_put.py       # Protective put strategy
│   ├── straddle.py             # Long straddle strategy
│   └── iron_condor.py          # Iron condor strategy
├── backtester/                 # Backtesting engine
│   ├── __init__.py
│   ├── backtest_engine.py      # Main backtesting logic
│   ├── portfolio_manager.py    # Portfolio and risk management
│   └── performance_analyzer.py # Performance analysis
├── risk/                       # Risk management
│   ├── __init__.py
│   ├── risk_metrics.py         # Risk calculations
│   ├── var_calculator.py       # VaR implementations
│   └── stress_testing.py       # Stress testing utilities
└── visualization/              # Plotting and visualization
    ├── __init__.py
    ├── strategy_visualizer.py   # Main visualization class
    ├── performance_plots.py     # Performance charts
    └── greeks_visualizer.py     # Greeks visualization

# Configuration and Documentation
├── config.yaml                 # Configuration parameters
├── requirements.txt            # Python dependencies
├── demo_notebook.ipynb         # Comprehensive demo
└── README.md                   # This file
```

## ⚙️ Configuration

The framework uses `config.yaml` for configuration management:

```yaml
# Data Settings
data:
  default_symbol: "AAPL"
  start_date: "2020-01-01"
  end_date: "2023-12-31"
  risk_free_rate: 0.05

# Trading Parameters
trading:
  initial_capital: 100000
  commission_per_contract: 1.0
  commission_per_share: 0.01

# Strategy Parameters
strategies:
  covered_call:
    strike_selection: "otm"
    otm_percentage: 0.05
    dte_range: [30, 45]

# Risk Management
risk:
  max_position_size: 0.1
  stop_loss: 0.5
  profit_target: 2.0
```

## 📈 Strategy Details

### Covered Call

- **Objective**: Generate income from stock holdings
- **Market View**: Neutral to slightly bullish
- **Risk**: Limited upside potential
- **Parameters**: Strike selection, DTE range, profit targets

### Protective Put

- **Objective**: Downside protection for long positions
- **Market View**: Bullish with downside protection
- **Risk**: Premium cost reduces returns
- **Parameters**: Strike selection, protection level, cost limits

### Long Straddle

- **Objective**: Profit from large price movements
- **Market View**: High volatility expected
- **Risk**: Time decay if price stays stable
- **Parameters**: Strike selection, volatility thresholds, time limits

### Iron Condor

- **Objective**: Profit from range-bound price action
- **Market View**: Low volatility expected
- **Risk**: Large moves in either direction
- **Parameters**: Wing width, strike spacing, credit targets

## 🔬 Risk Management Features

### Portfolio-Level Risk Controls

- Position sizing based on Kelly Criterion
- Maximum portfolio risk limits
- Correlation-based exposure limits
- Dynamic drawdown monitoring

### Risk Metrics

- **Value at Risk (VaR)**: Historical, parametric, Monte Carlo
- **Expected Shortfall**: Conditional VaR for tail risk
- **Greeks Exposure**: Portfolio-level Greeks tracking
- **Stress Testing**: Scenario analysis and sensitivity testing

### Performance Analytics

- Sharpe, Sortino, and Calmar ratios
- Maximum drawdown and recovery analysis
- Win rate and profit factor calculations
- Performance attribution by strategy/time period

## 📊 Visualization Capabilities

### Performance Charts

- Portfolio value over time
- Drawdown analysis
- Monthly returns heatmap
- Risk-return scatter plots

### Trade Analysis

- P&L distribution histograms
- Cumulative P&L tracking
- Trade duration analysis
- Win/loss ratio visualization

### Greeks Visualization

- Greeks vs underlying price
- Time decay analysis
- Volatility sensitivity
- Portfolio Greeks tracking

### Interactive Dashboards

- Plotly-based interactive charts
- Real-time metric updates
- Scenario analysis tools
- Export capabilities

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=options_backtester --cov-report=html

# Run specific test module
python -m pytest tests/test_strategies.py -v
```

## 📚 Documentation

### API Documentation

- Comprehensive docstrings for all classes and methods
- Type hints for better IDE support
- Usage examples in docstrings

### Educational Resources

- Options trading strategy explanations
- Risk management best practices
- Quantitative finance concepts
- Implementation details and assumptions

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/new-strategy`
3. **Make your changes** with proper tests and documentation
4. **Run the test suite**: `pytest tests/`
5. **Submit a pull request** with a clear description

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run linting
black options_backtester/
flake8 options_backtester/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

**Important**: This software is for educational and research purposes only. It is not intended as investment advice or for live trading without proper due diligence. Options trading involves significant risk and may not be suitable for all investors. Past performance does not guarantee future results.

**Risk Warnings**:

- Options can expire worthless
- Limited time value decay
- High volatility can cause significant losses
- Margin requirements may apply
- Tax implications vary by jurisdiction

Always consult with qualified financial advisors before making investment decisions.

## 🆘 Support

### Getting Help

- **Documentation**: Check the demo notebook and API documentation
- **Issues**: Report bugs or request features via GitHub Issues
- **Discussions**: Join the community discussions for questions and ideas

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed via `pip install -r requirements.txt`
2. **Data Issues**: Check internet connection for yfinance data downloads
3. **Performance**: Large backtests may require significant memory and processing time
4. **Plotting Issues**: Ensure matplotlib backend is properly configured

### Performance Optimization Tips

- Use vectorized operations where possible
- Limit the number of Monte Carlo simulations for faster results
- Cache expensive calculations
- Use parallel processing for multiple strategy backtests

## 🚀 Future Enhancements

### Planned Features

- **Real Options Data**: Integration with professional data providers
- **Machine Learning**: ML-based signal generation and optimization
- **Live Trading**: Paper trading and live execution capabilities
- **Advanced Strategies**: Exotic options and complex multi-leg strategies
- **Portfolio Optimization**: Modern portfolio theory integration
- **Alternative Models**: Binomial trees, Monte Carlo pricing
- **Backtesting Improvements**: Walk-forward analysis, regime detection

### Research Applications

- Academic research in options pricing and strategy effectiveness
- Quantitative strategy development and validation
- Risk management system development
- Educational tool for finance students and professionals

---

## 🎯 Quick Links

- [📊 Demo Notebook](demo_notebook.ipynb)
- [📖 API Documentation](docs/)
- [🐛 Report Issues](https://github.com/your-username/options-backtester/issues)
- [💬 Discussions](https://github.com/your-username/options-backtester/discussions)
- [📈 Examples](examples/)

---

**Built with ❤️ for the quantitative finance community**

_Happy Trading! 📈_

