"""
Base strategy class for options trading strategies.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class Position:
    """Represents a single options position."""

    def __init__(
        self,
        symbol: str,
        option_type: str,
        strike: float,
        expiration: datetime,
        quantity: int,
        entry_price: float,
        entry_date: datetime,
        volatility: float = 0.25,
        commission: float = 0.0
    ):
        """
        Initialize a position.

        Args:
            symbol: Underlying symbol
            option_type: 'call', 'put', or 'stock'
            strike: Strike price (0 for stock)
            expiration: Expiration date
            quantity: Number of contracts/shares (positive for long, negative for short)
            entry_price: Entry price
            entry_date: Entry date
            volatility: Implied volatility
            commission: Commission paid
        """
        self.symbol = symbol
        self.option_type = option_type.lower()
        self.strike = strike
        self.expiration = expiration
        self.quantity = quantity
        self.entry_price = entry_price
        self.entry_date = entry_date
        self.volatility = volatility
        self.commission = commission
        self.exit_price = None
        self.exit_date = None
        self.is_closed = False

    def close_position(self, exit_price: float, exit_date: datetime, commission: float = 0.0):
        """Close the position."""
        self.exit_price = exit_price
        self.exit_date = exit_date
        self.commission += commission
        self.is_closed = True

    def get_pnl(self) -> float:
        """Calculate P&L for the position."""
        if not self.is_closed or self.exit_price is None:
            return 0.0

        if self.option_type == 'stock':
            multiplier = 1
        else:
            multiplier = 100  # Options multiplier

        gross_pnl = self.quantity * \
            (self.exit_price - self.entry_price) * multiplier
        net_pnl = gross_pnl - self.commission

        return net_pnl

    def to_dict(self) -> Dict:
        """Convert position to dictionary."""
        return {
            'symbol': self.symbol,
            'option_type': self.option_type,
            'strike': self.strike,
            'expiration': self.expiration,
            'quantity': self.quantity,
            'entry_price': self.entry_price,
            'entry_date': self.entry_date,
            'exit_price': self.exit_price,
            'exit_date': self.exit_date,
            'volatility': self.volatility,
            'commission': self.commission,
            'is_closed': self.is_closed,
            'pnl': self.get_pnl()
        }


class Trade:
    """Represents a complete trade with multiple positions."""

    def __init__(self, strategy_name: str, entry_date: datetime):
        """
        Initialize a trade.

        Args:
            strategy_name: Name of the strategy
            entry_date: Trade entry date
        """
        self.strategy_name = strategy_name
        self.entry_date = entry_date
        self.exit_date = None
        self.positions: List[Position] = []
        self.is_closed = False

    def add_position(self, position: Position):
        """Add a position to the trade."""
        self.positions.append(position)

    def close_trade(self, exit_date: datetime):
        """Close all positions in the trade."""
        self.exit_date = exit_date
        self.is_closed = True

    def get_total_pnl(self) -> float:
        """Calculate total P&L for the trade."""
        return sum(pos.get_pnl() for pos in self.positions)

    def get_max_loss(self) -> float:
        """Calculate maximum possible loss."""
        # This is strategy-specific and should be overridden
        return 0.0

    def get_max_profit(self) -> float:
        """Calculate maximum possible profit."""
        # This is strategy-specific and should be overridden
        return float('inf')

    def to_dict(self) -> Dict:
        """Convert trade to dictionary."""
        return {
            'strategy_name': self.strategy_name,
            'entry_date': self.entry_date,
            'exit_date': self.exit_date,
            'is_closed': self.is_closed,
            'total_pnl': self.get_total_pnl(),
            'max_loss': self.get_max_loss(),
            'max_profit': self.get_max_profit(),
            'positions': [pos.to_dict() for pos in self.positions],
            'num_positions': len(self.positions)
        }


class BaseStrategy(ABC):
    """
    Abstract base class for options trading strategies.
    """

    def __init__(
        self,
        name: str,
        symbol: str,
        initial_capital: float = 100000.0,
        commission_per_contract: float = 1.0,
        commission_per_share: float = 0.01
    ):
        """
        Initialize the base strategy.

        Args:
            name: Strategy name
            symbol: Underlying symbol
            initial_capital: Initial capital
            commission_per_contract: Commission per options contract
            commission_per_share: Commission per share for stocks
        """
        self.name = name
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.commission_per_contract = commission_per_contract
        self.commission_per_share = commission_per_share

        # Strategy state
        self.trades: List[Trade] = []
        self.active_positions: List[Position] = []
        self.performance_history = []

        # Strategy parameters (to be set by subclasses)
        self.parameters = {}

    @abstractmethod
    def generate_signals(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> Dict[str, any]:
        """
        Generate trading signals based on market data.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            Dictionary with signal information
        """
        pass

    @abstractmethod
    def enter_trade(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime,
        signal: Dict[str, any]
    ) -> Optional[Trade]:
        """
        Enter a new trade based on the signal.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date
            signal: Signal information

        Returns:
            Trade object if trade was entered, None otherwise
        """
        pass

    @abstractmethod
    def exit_conditions_met(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Check if exit conditions are met for a trade.

        Args:
            trade: Trade to check
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if exit conditions are met
        """
        pass

    @abstractmethod
    def exit_trade(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Exit a trade.

        Args:
            trade: Trade to exit
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if trade was successfully exited
        """
        pass

    def calculate_position_size(
        self,
        risk_amount: float,
        max_loss_per_trade: float
    ) -> int:
        """
        Calculate position size based on risk management rules.

        Args:
            risk_amount: Amount willing to risk
            max_loss_per_trade: Maximum loss per trade

        Returns:
            Position size (number of contracts)
        """
        if max_loss_per_trade <= 0:
            return 0

        position_size = int(risk_amount / max_loss_per_trade)
        return max(position_size, 1)  # Minimum 1 contract

    def calculate_commission(self, position: Position) -> float:
        """Calculate commission for a position."""
        if position.option_type == 'stock':
            return abs(position.quantity) * self.commission_per_share
        else:
            return abs(position.quantity) * self.commission_per_contract

    def update_capital(self, pnl: float):
        """Update current capital with P&L."""
        self.current_capital += pnl

    def get_active_trades(self) -> List[Trade]:
        """Get all active trades."""
        return [trade for trade in self.trades if not trade.is_closed]

    def get_closed_trades(self) -> List[Trade]:
        """Get all closed trades."""
        return [trade for trade in self.trades if trade.is_closed]

    def calculate_performance_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics for the strategy."""
        closed_trades = self.get_closed_trades()

        if not closed_trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0.0,
                'total_pnl': 0.0,
                'average_win': 0.0,
                'average_loss': 0.0,
                'profit_factor': 0.0,
                'max_drawdown': 0.0,
                'sharpe_ratio': 0.0,
                'return_percentage': 0.0
            }

        # Basic metrics
        total_trades = len(closed_trades)
        pnls = [trade.get_total_pnl() for trade in closed_trades]

        winning_trades = [pnl for pnl in pnls if pnl > 0]
        losing_trades = [pnl for pnl in pnls if pnl < 0]

        win_rate = len(winning_trades) / \
            total_trades if total_trades > 0 else 0.0
        total_pnl = sum(pnls)

        average_win = np.mean(winning_trades) if winning_trades else 0.0
        average_loss = np.mean(losing_trades) if losing_trades else 0.0

        # Profit factor
        gross_profit = sum(winning_trades) if winning_trades else 0.0
        gross_loss = abs(sum(losing_trades)) if losing_trades else 0.0
        profit_factor = gross_profit / \
            gross_loss if gross_loss > 0 else float('inf')

        # Drawdown calculation
        cumulative_pnl = np.cumsum([0] + pnls)
        running_max = np.maximum.accumulate(cumulative_pnl)
        drawdown = cumulative_pnl - running_max
        max_drawdown = abs(np.min(drawdown))

        # Return percentage
        return_percentage = (total_pnl / self.initial_capital) * 100

        # Sharpe ratio (simplified)
        if len(pnls) > 1:
            returns_std = np.std(pnls)
            sharpe_ratio = (np.mean(pnls) / returns_std) * \
                np.sqrt(252) if returns_std > 0 else 0.0
        else:
            sharpe_ratio = 0.0

        return {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate * 100,
            'total_pnl': total_pnl,
            'average_win': average_win,
            'average_loss': average_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'return_percentage': return_percentage,
            'current_capital': self.current_capital
        }

    def get_portfolio_summary(self, current_date: datetime) -> Dict[str, any]:
        """Get current portfolio summary."""
        active_trades = self.get_active_trades()

        return {
            'current_date': current_date,
            'current_capital': self.current_capital,
            'initial_capital': self.initial_capital,
            'active_trades': len(active_trades),
            'total_trades': len(self.trades),
            'active_positions': len(self.active_positions),
            'performance_metrics': self.calculate_performance_metrics()
        }

    def export_trades_to_dataframe(self) -> pd.DataFrame:
        """Export all trades to a pandas DataFrame."""
        if not self.trades:
            return pd.DataFrame()

        trade_data = []
        for trade in self.trades:
            trade_dict = trade.to_dict()

            # Flatten positions data
            for i, position in enumerate(trade_dict['positions']):
                row = {
                    'trade_id': id(trade),
                    'strategy_name': trade_dict['strategy_name'],
                    'entry_date': trade_dict['entry_date'],
                    'exit_date': trade_dict['exit_date'],
                    'is_closed': trade_dict['is_closed'],
                    'trade_pnl': trade_dict['total_pnl'],
                    'position_index': i,
                    **position
                }
                trade_data.append(row)

        return pd.DataFrame(trade_data)

    def set_parameters(self, **kwargs):
        """Set strategy parameters."""
        self.parameters.update(kwargs)

    def get_parameters(self) -> Dict[str, any]:
        """Get current strategy parameters."""
        return self.parameters.copy()

    def reset(self):
        """Reset the strategy to initial state."""
        self.current_capital = self.initial_capital
        self.trades.clear()
        self.active_positions.clear()
        self.performance_history.clear()

