"""
Covered Call strategy implementation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
from .base_strategy import BaseStrategy, Position, Trade
import logging

logger = logging.getLogger(__name__)


class CoveredCall(BaseStrategy):
    """
    Covered Call strategy: Own stock + sell call option.

    This strategy involves:
    1. Owning 100 shares of stock per contract
    2. Selling call options against the stock position
    3. Collecting premium while limiting upside potential
    """

    def __init__(
        self,
        symbol: str,
        initial_capital: float = 100000.0,
        commission_per_contract: float = 1.0,
        commission_per_share: float = 0.01,
        **kwargs
    ):
        """
        Initialize Covered Call strategy.

        Args:
            symbol: Underlying symbol
            initial_capital: Initial capital
            commission_per_contract: Commission per options contract
            commission_per_share: Commission per share
            **kwargs: Additional strategy parameters
        """
        super().__init__(
            name="Covered Call",
            symbol=symbol,
            initial_capital=initial_capital,
            commission_per_contract=commission_per_contract,
            commission_per_share=commission_per_share
        )

        # Default parameters
        default_params = {
            'strike_selection': 'otm',  # 'otm', 'atm', 'itm'
            'otm_percentage': 0.05,     # 5% out of the money
            'dte_min': 30,              # Minimum days to expiration
            'dte_max': 45,              # Maximum days to expiration
            'max_position_size': 0.25,  # Maximum 25% of capital per trade
            'profit_target': 0.5,       # 50% profit target
            # 200% stop loss (let assignment happen)
            'stop_loss': 2.0,
            'min_premium': 0.50,        # Minimum premium to collect
            'max_delta': 0.30,          # Maximum delta for sold calls
            'min_volume': 10,           # Minimum option volume
            'min_open_interest': 50     # Minimum open interest
        }

        default_params.update(kwargs)
        self.set_parameters(**default_params)

    def generate_signals(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> Dict[str, any]:
        """
        Generate covered call signals.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            Signal dictionary
        """
        signal = {
            'action': 'hold',
            'reason': '',
            'strength': 0.0,
            'call_option': None,
            'stock_price': None
        }

        try:
            # Get current stock price
            current_stock_data = market_data[market_data.index <= current_date]
            if current_stock_data.empty:
                signal['reason'] = 'No stock data available'
                return signal

            current_price = current_stock_data['Close'].iloc[-1]
            signal['stock_price'] = current_price

            # Check if we already have active positions
            active_trades = self.get_active_trades()
            if active_trades:
                signal['reason'] = 'Already have active covered call position'
                return signal

            # Filter options data for calls only
            calls_data = options_data[options_data['type'] == 'call'].copy()

            if calls_data.empty:
                signal['reason'] = 'No call options data available'
                return signal

            # Filter by days to expiration
            calls_data['expiration_date'] = pd.to_datetime(
                calls_data['expiration'])
            calls_data['dte'] = (
                calls_data['expiration_date'] - current_date).dt.days

            calls_data = calls_data[
                (calls_data['dte'] >= self.parameters['dte_min']) &
                (calls_data['dte'] <= self.parameters['dte_max'])
            ]

            if calls_data.empty:
                signal['reason'] = 'No calls within DTE range'
                return signal

            # Filter by liquidity requirements
            calls_data = calls_data[
                (calls_data['volume'].fillna(0) >= self.parameters['min_volume']) &
                (calls_data['openInterest'].fillna(0) >=
                 self.parameters['min_open_interest'])
            ]

            if calls_data.empty:
                signal['reason'] = 'No liquid call options available'
                return signal

            # Select strike based on strategy
            selected_call = self._select_call_strike(calls_data, current_price)

            if selected_call is None:
                signal['reason'] = 'No suitable call option found'
                return signal

            # Check minimum premium requirement
            premium = selected_call.get(
                'ask', selected_call.get('lastPrice', 0))
            if premium < self.parameters['min_premium']:
                signal['reason'] = f'Premium too low: ${premium:.2f}'
                return signal

            # Check delta requirement if available
            if 'delta' in selected_call and pd.notna(selected_call['delta']):
                if selected_call['delta'] > self.parameters['max_delta']:
                    signal['reason'] = f'Delta too high: {selected_call["delta"]:.3f}'
                    return signal

            # Check if we have enough capital
            stock_cost = current_price * 100  # 100 shares per contract
            available_capital = self.current_capital * \
                self.parameters['max_position_size']

            if stock_cost > available_capital:
                signal['reason'] = f'Insufficient capital: need ${stock_cost:.2f}, have ${available_capital:.2f}'
                return signal

            # Generate buy signal
            signal['action'] = 'enter'
            signal['reason'] = f'Covered call opportunity: {selected_call["strike"]} strike, ${premium:.2f} premium'
            signal['strength'] = min(
                premium / self.parameters['min_premium'], 2.0)
            signal['call_option'] = selected_call

        except Exception as e:
            logger.error(f"Error generating covered call signal: {e}")
            signal['reason'] = f'Error: {str(e)}'

        return signal

    def _select_call_strike(self, calls_data: pd.DataFrame, current_price: float) -> Optional[Dict]:
        """Select the appropriate call strike based on strategy parameters."""

        if self.parameters['strike_selection'] == 'atm':
            # Find closest to at-the-money
            calls_data['strike_diff'] = abs(
                calls_data['strike'] - current_price)
            best_call = calls_data.loc[calls_data['strike_diff'].idxmin()]

        elif self.parameters['strike_selection'] == 'otm':
            # Find out-of-the-money calls
            otm_target = current_price * \
                (1 + self.parameters['otm_percentage'])
            otm_calls = calls_data[calls_data['strike'] >= otm_target]

            if otm_calls.empty:
                return None

            # Select the closest to our target
            otm_calls['strike_diff'] = abs(otm_calls['strike'] - otm_target)
            best_call = otm_calls.loc[otm_calls['strike_diff'].idxmin()]

        elif self.parameters['strike_selection'] == 'itm':
            # Find in-the-money calls
            itm_calls = calls_data[calls_data['strike'] < current_price]

            if itm_calls.empty:
                return None

            # Select the highest strike that's still ITM
            best_call = itm_calls.loc[itm_calls['strike'].idxmax()]

        else:
            return None

        return best_call.to_dict()

    def enter_trade(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime,
        signal: Dict[str, any]
    ) -> Optional[Trade]:
        """
        Enter a covered call trade.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date
            signal: Signal information

        Returns:
            Trade object if successful, None otherwise
        """
        if signal['action'] != 'enter' or signal['call_option'] is None:
            return None

        try:
            call_option = signal['call_option']
            stock_price = signal['stock_price']

            # Create new trade
            trade = Trade(strategy_name=self.name, entry_date=current_date)

            # Calculate position size (number of contracts)
            available_capital = self.current_capital * \
                self.parameters['max_position_size']
            stock_cost_per_contract = stock_price * 100
            max_contracts = int(available_capital / stock_cost_per_contract)

            if max_contracts < 1:
                logger.warning("Insufficient capital for covered call trade")
                return None

            position_size = max_contracts

            # Buy stock position (100 shares per contract)
            stock_shares = position_size * 100
            stock_commission = self.calculate_commission(
                Position('', 'stock', 0, current_date,
                         stock_shares, stock_price, current_date)
            )

            stock_position = Position(
                symbol=self.symbol,
                option_type='stock',
                strike=0,
                expiration=current_date +
                timedelta(days=365),  # Stock doesn't expire
                quantity=stock_shares,
                entry_price=stock_price,
                entry_date=current_date,
                commission=stock_commission
            )

            # Sell call option
            call_price = call_option.get(
                'bid', call_option.get('lastPrice', 0))
            call_strike = call_option['strike']
            call_expiration = pd.to_datetime(call_option['expiration'])
            call_volatility = call_option.get('impliedVolatility', 0.25)

            call_commission = self.calculate_commission(
                Position('', 'call', 0, current_date, -
                         position_size, call_price, current_date)
            )

            call_position = Position(
                symbol=self.symbol,
                option_type='call',
                strike=call_strike,
                expiration=call_expiration,
                quantity=-position_size,  # Negative for short position
                entry_price=call_price,
                entry_date=current_date,
                volatility=call_volatility,
                commission=call_commission
            )

            # Add positions to trade
            trade.add_position(stock_position)
            trade.add_position(call_position)

            # Update capital (subtract stock cost, add option premium, subtract commissions)
            stock_cost = stock_shares * stock_price
            option_premium = position_size * call_price * 100
            total_commission = stock_commission + call_commission

            net_cash_flow = option_premium - stock_cost - total_commission
            self.update_capital(net_cash_flow)

            # Add to trades list
            self.trades.append(trade)

            logger.info(
                f"Entered covered call trade: {position_size} contracts at ${call_strike} strike")

            return trade

        except Exception as e:
            logger.error(f"Error entering covered call trade: {e}")
            return None

    def exit_conditions_met(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Check if exit conditions are met for covered call trade.

        Args:
            trade: Trade to check
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if exit conditions are met
        """
        try:
            # Find the call position
            call_position = None
            for pos in trade.positions:
                if pos.option_type == 'call' and pos.quantity < 0:
                    call_position = pos
                    break

            if call_position is None:
                return True  # No call position found, exit trade

            # Check expiration
            if current_date >= call_position.expiration:
                return True

            # Get current option price
            current_call_data = options_data[
                (options_data['type'] == 'call') &
                (options_data['strike'] == call_position.strike) &
                (pd.to_datetime(
                    options_data['expiration']) == call_position.expiration)
            ]

            if current_call_data.empty:
                return True  # Can't find current option price, exit

            current_call_price = current_call_data.iloc[0].get(
                'ask', current_call_data.iloc[0].get('lastPrice', 0))

            # Check profit target (buy back call at 50% profit)
            entry_price = call_position.entry_price
            profit_pct = (entry_price - current_call_price) / entry_price

            if profit_pct >= self.parameters['profit_target']:
                return True

            # Check stop loss (call option price increased significantly)
            loss_pct = (current_call_price - entry_price) / entry_price

            if loss_pct >= self.parameters['stop_loss']:
                return True

            # Check if we're close to expiration (within 7 days)
            days_to_expiry = (call_position.expiration - current_date).days
            if days_to_expiry <= 7:
                return True

            return False

        except Exception as e:
            logger.error(f"Error checking covered call exit conditions: {e}")
            return True  # Exit on error

    def exit_trade(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Exit a covered call trade.

        Args:
            trade: Trade to exit
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if trade was successfully exited
        """
        try:
            # Get current stock price
            current_stock_data = market_data[market_data.index <= current_date]
            if current_stock_data.empty:
                return False

            current_stock_price = current_stock_data['Close'].iloc[-1]

            total_pnl = 0.0

            for position in trade.positions:
                if position.option_type == 'stock':
                    # Sell stock
                    exit_commission = self.calculate_commission(position)
                    position.close_position(
                        current_stock_price, current_date, exit_commission)

                    # Update capital with stock sale proceeds
                    stock_proceeds = position.quantity * current_stock_price - exit_commission
                    self.update_capital(stock_proceeds)

                elif position.option_type == 'call' and position.quantity < 0:
                    # Buy back call option (close short position)
                    current_call_data = options_data[
                        (options_data['type'] == 'call') &
                        (options_data['strike'] == position.strike) &
                        (pd.to_datetime(
                            options_data['expiration']) == position.expiration)
                    ]

                    if not current_call_data.empty:
                        current_call_price = current_call_data.iloc[0].get(
                            'ask', current_call_data.iloc[0].get('lastPrice', 0))
                    else:
                        # If option expired or can't find price, assume it's worthless
                        current_call_price = 0.01 if current_date < position.expiration else 0.0

                    exit_commission = self.calculate_commission(position)
                    position.close_position(
                        current_call_price, current_date, exit_commission)

                    # Update capital (we're buying back a short position)
                    call_cost = abs(position.quantity) * \
                        current_call_price * 100 + exit_commission
                    self.update_capital(-call_cost)

                total_pnl += position.get_pnl()

            # Close the trade
            trade.close_trade(current_date)

            logger.info(
                f"Exited covered call trade with P&L: ${total_pnl:.2f}")

            return True

        except Exception as e:
            logger.error(f"Error exiting covered call trade: {e}")
            return False

    def get_max_loss(self, trade: Trade, current_stock_price: float) -> float:
        """Calculate maximum loss for a covered call trade."""
        stock_position = None
        call_position = None

        for pos in trade.positions:
            if pos.option_type == 'stock':
                stock_position = pos
            elif pos.option_type == 'call':
                call_position = pos

        if not stock_position or not call_position:
            return 0.0

        # Max loss occurs if stock goes to zero
        # We lose the stock value minus the premium collected
        stock_value = stock_position.quantity * stock_position.entry_price
        premium_collected = abs(call_position.quantity) * \
            call_position.entry_price * 100

        max_loss = stock_value - premium_collected
        return max_loss

    def get_max_profit(self, trade: Trade) -> float:
        """Calculate maximum profit for a covered call trade."""
        stock_position = None
        call_position = None

        for pos in trade.positions:
            if pos.option_type == 'stock':
                stock_position = pos
            elif pos.option_type == 'call':
                call_position = pos

        if not stock_position or not call_position:
            return 0.0

        # Max profit occurs if stock is at or above strike at expiration
        stock_cost = stock_position.quantity * stock_position.entry_price
        stock_sale_proceeds = stock_position.quantity * call_position.strike
        premium_collected = abs(call_position.quantity) * \
            call_position.entry_price * 100

        max_profit = stock_sale_proceeds - stock_cost + premium_collected
        return max_profit

    def calculate_break_even(self, trade: Trade) -> float:
        """Calculate break-even price for a covered call trade."""
        stock_position = None
        call_position = None

        for pos in trade.positions:
            if pos.option_type == 'stock':
                stock_position = pos
            elif pos.option_type == 'call':
                call_position = pos

        if not stock_position or not call_position:
            return 0.0

        # Break-even = stock entry price - premium collected per share
        premium_per_share = call_position.entry_price
        break_even = stock_position.entry_price - premium_per_share

        return break_even

