"""
Portfolio management and risk management functionality.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class PortfolioManager:
    """
    Manages portfolio allocation, risk management, and position sizing.
    """

    def __init__(self, initial_capital: float = 100000.0):
        """
        Initialize portfolio manager.

        Args:
            initial_capital: Initial capital amount
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions = {}
        self.portfolio_history = []

        # Risk management parameters
        self.risk_config = {
            'max_portfolio_risk': 0.20,        # Maximum 20% of portfolio at risk
            'max_position_size': 0.10,         # Maximum 10% per position
            'max_correlation_exposure': 0.30,   # Maximum exposure to correlated positions
            'stop_loss_multiplier': 2.0,       # Stop loss at 2x credit received
            'profit_target_multiplier': 0.5,   # Profit target at 50% of max profit
            # Stop trading if drawdown exceeds 25%
            'max_drawdown_limit': 0.25,
            'position_concentration_limit': 5,  # Max positions in same underlying
            'var_confidence_level': 0.95,      # VaR confidence level
            'var_lookback_days': 252           # VaR calculation lookback period
        }

        # Portfolio tracking
        self.daily_returns = []
        self.drawdown_series = []
        self.max_drawdown = 0.0
        self.peak_portfolio_value = initial_capital

    def set_risk_parameters(self, **kwargs):
        """Update risk management parameters."""
        self.risk_config.update(kwargs)

    def calculate_position_size(
        self,
        strategy_name: str,
        max_loss: float,
        confidence_level: float = 0.95,
        kelly_fraction: float = 0.25
    ) -> int:
        """
        Calculate optimal position size using Kelly Criterion and risk limits.

        Args:
            strategy_name: Name of the strategy
            max_loss: Maximum loss per contract
            confidence_level: Confidence level for risk calculation
            kelly_fraction: Fraction of Kelly criterion to use (for safety)

        Returns:
            Recommended position size (number of contracts)
        """
        try:
            # Calculate maximum risk amount based on portfolio
            max_risk_amount = self.current_capital * \
                self.risk_config['max_position_size']

            # Basic position size based on max loss
            if max_loss <= 0:
                return 0

            basic_size = int(max_risk_amount / max_loss)

            # Apply Kelly Criterion if we have historical data
            kelly_size = self._calculate_kelly_position_size(
                strategy_name, max_loss, kelly_fraction
            )

            # Use the smaller of the two
            recommended_size = min(
                basic_size, kelly_size) if kelly_size > 0 else basic_size

            # Apply additional risk constraints
            recommended_size = self._apply_risk_constraints(
                strategy_name, recommended_size, max_loss
            )

            return max(recommended_size, 0)

        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 1  # Conservative fallback

    def _calculate_kelly_position_size(
        self,
        strategy_name: str,
        max_loss: float,
        kelly_fraction: float
    ) -> int:
        """Calculate position size using Kelly Criterion."""
        try:
            # Get historical performance for this strategy
            strategy_trades = [
                trade for trade in self.portfolio_history
                if trade.get('strategy') == strategy_name and trade.get('pnl') is not None
            ]

            if len(strategy_trades) < 10:  # Need sufficient history
                return 0

            # Calculate win rate and average win/loss
            pnls = [trade['pnl'] for trade in strategy_trades]
            wins = [pnl for pnl in pnls if pnl > 0]
            losses = [pnl for pnl in pnls if pnl < 0]

            if not wins or not losses:
                return 0

            win_rate = len(wins) / len(pnls)
            avg_win = np.mean(wins)
            avg_loss = abs(np.mean(losses))

            # Kelly formula: f = (bp - q) / b
            # where b = avg_win/avg_loss, p = win_rate, q = 1-win_rate
            if avg_loss == 0:
                return 0

            b = avg_win / avg_loss
            p = win_rate
            q = 1 - win_rate

            kelly_f = (b * p - q) / b

            # Apply safety fraction
            kelly_f *= kelly_fraction

            # Convert to position size
            if kelly_f > 0 and max_loss > 0:
                kelly_capital = self.current_capital * kelly_f
                kelly_size = int(kelly_capital / max_loss)
                return max(kelly_size, 0)

            return 0

        except Exception as e:
            logger.warning(f"Error in Kelly calculation: {e}")
            return 0

    def _apply_risk_constraints(
        self,
        strategy_name: str,
        base_size: int,
        max_loss: float
    ) -> int:
        """Apply additional risk management constraints."""

        # Check maximum drawdown limit
        current_drawdown = self._calculate_current_drawdown()
        if current_drawdown > self.risk_config['max_drawdown_limit']:
            logger.warning(
                f"Maximum drawdown exceeded: {current_drawdown:.1%}")
            return 0  # Stop trading

        # Check position concentration
        underlying_positions = self._count_positions_by_underlying(
            strategy_name)
        if underlying_positions >= self.risk_config['position_concentration_limit']:
            logger.warning(
                f"Position concentration limit reached for {strategy_name}")
            return int(base_size * 0.5)  # Reduce size

        # Check total portfolio risk
        total_risk = self._calculate_total_portfolio_risk()
        if total_risk > self.risk_config['max_portfolio_risk']:
            risk_reduction_factor = self.risk_config['max_portfolio_risk'] / total_risk
            base_size = int(base_size * risk_reduction_factor)

        return base_size

    def _calculate_current_drawdown(self) -> float:
        """Calculate current portfolio drawdown."""
        if self.current_capital >= self.peak_portfolio_value:
            self.peak_portfolio_value = self.current_capital
            return 0.0

        drawdown = (self.peak_portfolio_value -
                    self.current_capital) / self.peak_portfolio_value
        self.max_drawdown = max(self.max_drawdown, drawdown)

        return drawdown

    def _count_positions_by_underlying(self, underlying: str) -> int:
        """Count number of active positions for an underlying."""
        count = 0
        for position_key, position in self.positions.items():
            if position.get('underlying') == underlying and position.get('active', False):
                count += 1
        return count

    def _calculate_total_portfolio_risk(self) -> float:
        """Calculate total portfolio risk as percentage of capital."""
        total_risk = 0.0

        for position_key, position in self.positions.items():
            if position.get('active', False):
                max_loss = position.get('max_loss', 0)
                total_risk += max_loss

        return total_risk / self.current_capital if self.current_capital > 0 else 0.0

    def calculate_var(
        self,
        confidence_level: float = None,
        lookback_days: int = None
    ) -> float:
        """
        Calculate Value at Risk (VaR) for the portfolio.

        Args:
            confidence_level: Confidence level (default from config)
            lookback_days: Lookback period in days (default from config)

        Returns:
            VaR value in dollars
        """
        if confidence_level is None:
            confidence_level = self.risk_config['var_confidence_level']

        if lookback_days is None:
            lookback_days = self.risk_config['var_lookback_days']

        if len(self.daily_returns) < 30:  # Need minimum history
            return 0.0

        try:
            # Use recent returns up to lookback period
            recent_returns = self.daily_returns[-lookback_days:]

            if not recent_returns:
                return 0.0

            # Calculate VaR using historical simulation
            returns_array = np.array(recent_returns)
            var_percentile = (1 - confidence_level) * 100
            var_return = np.percentile(returns_array, var_percentile)

            # Convert to dollar amount
            var_dollars = abs(var_return * self.current_capital)

            return var_dollars

        except Exception as e:
            logger.error(f"Error calculating VaR: {e}")
            return 0.0

    def calculate_expected_shortfall(
        self,
        confidence_level: float = None,
        lookback_days: int = None
    ) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR).

        Args:
            confidence_level: Confidence level (default from config)
            lookback_days: Lookback period in days (default from config)

        Returns:
            Expected Shortfall in dollars
        """
        if confidence_level is None:
            confidence_level = self.risk_config['var_confidence_level']

        if lookback_days is None:
            lookback_days = self.risk_config['var_lookback_days']

        if len(self.daily_returns) < 30:
            return 0.0

        try:
            recent_returns = self.daily_returns[-lookback_days:]
            returns_array = np.array(recent_returns)

            # Find VaR threshold
            var_percentile = (1 - confidence_level) * 100
            var_threshold = np.percentile(returns_array, var_percentile)

            # Calculate expected shortfall (average of returns worse than VaR)
            tail_returns = returns_array[returns_array <= var_threshold]

            if len(tail_returns) == 0:
                return 0.0

            expected_shortfall_return = np.mean(tail_returns)
            expected_shortfall_dollars = abs(
                expected_shortfall_return * self.current_capital)

            return expected_shortfall_dollars

        except Exception as e:
            logger.error(f"Error calculating Expected Shortfall: {e}")
            return 0.0

    def update_portfolio_value(self, new_value: float, date: datetime = None):
        """Update portfolio value and calculate returns."""
        if date is None:
            date = datetime.now()

        # Calculate daily return
        if self.current_capital > 0:
            daily_return = (new_value - self.current_capital) / \
                self.current_capital
            self.daily_returns.append(daily_return)

        # Update capital
        self.current_capital = new_value

        # Update drawdown tracking
        current_drawdown = self._calculate_current_drawdown()
        self.drawdown_series.append({
            'date': date,
            'portfolio_value': new_value,
            'drawdown': current_drawdown
        })

        # Trim history to reasonable size
        if len(self.daily_returns) > 1000:
            self.daily_returns = self.daily_returns[-1000:]

        if len(self.drawdown_series) > 1000:
            self.drawdown_series = self.drawdown_series[-1000:]

    def add_position(
        self,
        position_id: str,
        strategy: str,
        underlying: str,
        position_type: str,
        quantity: int,
        entry_price: float,
        max_loss: float,
        max_profit: float,
        entry_date: datetime = None
    ):
        """Add a new position to the portfolio."""
        if entry_date is None:
            entry_date = datetime.now()

        self.positions[position_id] = {
            'strategy': strategy,
            'underlying': underlying,
            'position_type': position_type,
            'quantity': quantity,
            'entry_price': entry_price,
            'entry_date': entry_date,
            'max_loss': max_loss,
            'max_profit': max_profit,
            'active': True,
            'current_pnl': 0.0
        }

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        exit_date: datetime = None,
        pnl: float = None
    ):
        """Close a position and record the result."""
        if position_id not in self.positions:
            return

        if exit_date is None:
            exit_date = datetime.now()

        position = self.positions[position_id]
        position['active'] = False
        position['exit_price'] = exit_price
        position['exit_date'] = exit_date

        if pnl is not None:
            position['final_pnl'] = pnl
        else:
            # Calculate PnL if not provided
            position['final_pnl'] = (
                exit_price - position['entry_price']) * position['quantity']

        # Add to portfolio history
        self.portfolio_history.append(position.copy())

    def update_position_pnl(self, position_id: str, current_pnl: float):
        """Update the current P&L of an active position."""
        if position_id in self.positions and self.positions[position_id]['active']:
            self.positions[position_id]['current_pnl'] = current_pnl

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get current portfolio summary."""
        active_positions = {k: v for k,
                            v in self.positions.items() if v['active']}

        total_unrealized_pnl = sum(pos['current_pnl']
                                   for pos in active_positions.values())
        total_max_loss = sum(pos['max_loss']
                             for pos in active_positions.values())
        total_max_profit = sum(pos['max_profit']
                               for pos in active_positions.values())

        # Calculate risk metrics
        current_drawdown = self._calculate_current_drawdown()
        var_95 = self.calculate_var(0.95)
        expected_shortfall = self.calculate_expected_shortfall(0.95)

        return {
            'current_capital': self.current_capital,
            'initial_capital': self.initial_capital,
            'total_return': (self.current_capital - self.initial_capital) / self.initial_capital,
            'active_positions': len(active_positions),
            'total_unrealized_pnl': total_unrealized_pnl,
            'total_max_loss': total_max_loss,
            'total_max_profit': total_max_profit,
            'portfolio_risk_pct': self._calculate_total_portfolio_risk(),
            'current_drawdown': current_drawdown,
            'max_drawdown': self.max_drawdown,
            'var_95': var_95,
            'expected_shortfall': expected_shortfall,
            'completed_trades': len(self.portfolio_history)
        }

    def get_risk_report(self) -> pd.DataFrame:
        """Generate detailed risk report."""
        active_positions = {k: v for k,
                            v in self.positions.items() if v['active']}

        risk_data = []
        for position_id, position in active_positions.items():
            risk_data.append({
                'position_id': position_id,
                'strategy': position['strategy'],
                'underlying': position['underlying'],
                'position_type': position['position_type'],
                'quantity': position['quantity'],
                'max_loss': position['max_loss'],
                'max_loss_pct': position['max_loss'] / self.current_capital,
                'current_pnl': position['current_pnl'],
                'days_held': (datetime.now() - position['entry_date']).days
            })

        return pd.DataFrame(risk_data)

    def check_risk_limits(self) -> Dict[str, bool]:
        """Check if any risk limits are breached."""
        checks = {}

        # Portfolio risk limit
        total_risk = self._calculate_total_portfolio_risk()
        checks['portfolio_risk_ok'] = total_risk <= self.risk_config['max_portfolio_risk']

        # Drawdown limit
        current_drawdown = self._calculate_current_drawdown()
        checks['drawdown_ok'] = current_drawdown <= self.risk_config['max_drawdown_limit']

        # Position concentration
        concentration_ok = True
        underlyings = {}
        for pos in self.positions.values():
            if pos['active']:
                underlying = pos['underlying']
                underlyings[underlying] = underlyings.get(underlying, 0) + 1
                if underlyings[underlying] > self.risk_config['position_concentration_limit']:
                    concentration_ok = False
                    break

        checks['concentration_ok'] = concentration_ok

        # VaR limit (if configured)
        if hasattr(self, 'var_limit'):
            var_95 = self.calculate_var(0.95)
            checks['var_ok'] = var_95 <= self.var_limit
        else:
            checks['var_ok'] = True

        return checks

    def get_performance_attribution(self) -> pd.DataFrame:
        """Analyze performance attribution by strategy."""
        if not self.portfolio_history:
            return pd.DataFrame()

        attribution_data = []

        # Group by strategy
        strategies = {}
        for trade in self.portfolio_history:
            strategy = trade['strategy']
            if strategy not in strategies:
                strategies[strategy] = []
            strategies[strategy].append(trade)

        for strategy, trades in strategies.items():
            pnls = [trade.get('final_pnl', 0) for trade in trades]

            attribution_data.append({
                'strategy': strategy,
                'total_trades': len(trades),
                'total_pnl': sum(pnls),
                'avg_pnl': np.mean(pnls),
                'win_rate': len([pnl for pnl in pnls if pnl > 0]) / len(pnls) if pnls else 0,
                'profit_factor': sum([pnl for pnl in pnls if pnl > 0]) / abs(sum([pnl for pnl in pnls if pnl < 0])) if any(pnl < 0 for pnl in pnls) else float('inf'),
                'contribution_to_returns': sum(pnls) / self.initial_capital
            })

        return pd.DataFrame(attribution_data)

