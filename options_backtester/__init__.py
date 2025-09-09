"""
Options Strategy Backtesting and Simulation Engine

A comprehensive Python platform for simulating, backtesting, and analyzing 
options trading strategies using historical data.
"""

__version__ = "1.0.0"
__author__ = "Options Backtester Team"

from .data import DataProvider
from .pricing import OptionsCalculator
from .strategies import CoveredCall, ProtectivePut, Straddle
from .backtester import BacktestEngine
from .risk import RiskMetrics

# Optional visualization import
try:
    from .visualization import StrategyVisualizer
except ImportError:
    StrategyVisualizer = None

__all__ = [
    'DataProvider',
    'OptionsCalculator',
    'CoveredCall',
    'ProtectivePut',
    'Straddle',
    'BacktestEngine',
    'RiskMetrics',
    'StrategyVisualizer'
]
