"""
Protective Put strategy implementation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
from .base_strategy import BaseStrategy, Position, Trade
import logging

logger = logging.getLogger(__name__)


class ProtectivePut(BaseStrategy):
    """
    Protective Put strategy: Own stock + buy put option for downside protection.

    This strategy involves:
    1. Owning 100 shares of stock per contract
    2. Buying put options for downside protection
    3. Limiting downside risk while maintaining upside potential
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
        Initialize Protective Put strategy.

        Args:
            symbol: Underlying symbol
            initial_capital: Initial capital
            commission_per_contract: Commission per options contract
            commission_per_share: Commission per share
            **kwargs: Additional strategy parameters
        """
        super().__init__(
            name="Protective Put",
            symbol=symbol,
            initial_capital=initial_capital,
            commission_per_contract=commission_per_contract,
            commission_per_share=commission_per_share
        )

        # Default parameters
        default_params = {
            'strike_selection': 'otm',  # 'otm', 'atm', 'itm'
            # 5% out of the money (below current price)
            'otm_percentage': 0.05,
            'dte_min': 30,              # Minimum days to expiration
            'dte_max': 60,              # Maximum days to expiration
            'max_position_size': 0.25,  # Maximum 25% of capital per trade
            'protection_level': 0.95,   # Protect 95% of stock value
            'profit_target': 0.20,      # 20% profit target on stock
            'max_put_cost': 0.03,       # Maximum 3% of stock price for put premium
            'min_delta': -0.20,         # Minimum delta for put options
            'min_volume': 10,           # Minimum option volume
            'min_open_interest': 50,    # Minimum open interest
            'volatility_threshold': 0.25,  # Enter when volatility is above this
            'trend_lookback': 20        # Days to look back for trend analysis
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
        Generate protective put signals.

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
            'put_option': None,
            'stock_price': None,
            'volatility': None,
            'trend_signal': None
        }

        try:
            # Get current stock price and recent data
            current_stock_data = market_data[market_data.index <= current_date]
            if current_stock_data.empty:
                signal['reason'] = 'No stock data available'
                return signal

            current_price = current_stock_data['Close'].iloc[-1]
            signal['stock_price'] = current_price

            # Check if we already have active positions
            active_trades = self.get_active_trades()
            if active_trades:
                signal['reason'] = 'Already have active protective put position'
                return signal

            # Calculate recent volatility
            if len(current_stock_data) >= self.parameters['trend_lookback']:
                recent_data = current_stock_data.tail(
                    self.parameters['trend_lookback'])
                returns = recent_data['Close'].pct_change().dropna()
                volatility = returns.std() * np.sqrt(252)  # Annualized
                signal['volatility'] = volatility

                # Check volatility threshold
                if volatility < self.parameters['volatility_threshold']:
                    signal['reason'] = f'Volatility too low: {volatility:.2%}'
                    return signal

            # Analyze trend (simple moving average)
            if len(current_stock_data) >= self.parameters['trend_lookback']:
                recent_data = current_stock_data.tail(
                    self.parameters['trend_lookback'])
                sma = recent_data['Close'].mean()

                if current_price > sma:
                    signal['trend_signal'] = 'bullish'
                else:
                    signal['trend_signal'] = 'bearish'
                    signal['reason'] = 'Bearish trend - not suitable for protective put'
                    return signal

            # Filter options data for puts only
            puts_data = options_data[options_data['type'] == 'put'].copy()

            if puts_data.empty:
                signal['reason'] = 'No put options data available'
                return signal

            # Filter by days to expiration
            puts_data['expiration_date'] = pd.to_datetime(
                puts_data['expiration'])
            puts_data['dte'] = (
                puts_data['expiration_date'] - current_date).dt.days

            puts_data = puts_data[
                (puts_data['dte'] >= self.parameters['dte_min']) &
                (puts_data['dte'] <= self.parameters['dte_max'])
            ]

            if puts_data.empty:
                signal['reason'] = 'No puts within DTE range'
                return signal

            # Filter by liquidity requirements
            puts_data = puts_data[
                (puts_data['volume'].fillna(0) >= self.parameters['min_volume']) &
                (puts_data['openInterest'].fillna(0) >=
                 self.parameters['min_open_interest'])
            ]

            if puts_data.empty:
                signal['reason'] = 'No liquid put options available'
                return signal

            # Select strike based on strategy
            selected_put = self._select_put_strike(puts_data, current_price)

            if selected_put is None:
                signal['reason'] = 'No suitable put option found'
                return signal

            # Check maximum put cost requirement
            put_premium = selected_put.get(
                'ask', selected_put.get('lastPrice', 0))
            max_premium = current_price * self.parameters['max_put_cost']

            if put_premium > max_premium:
                signal['reason'] = f'Put premium too expensive: ${put_premium:.2f} > ${max_premium:.2f}'
                return signal

            # Check delta requirement if available
            if 'delta' in selected_put and pd.notna(selected_put['delta']):
                # Delta should be negative
                if selected_put['delta'] > self.parameters['min_delta']:
                    signal['reason'] = f'Put delta too high: {selected_put["delta"]:.3f}'
                    return signal

            # Check if we have enough capital
            stock_cost = current_price * 100  # 100 shares per contract
            put_cost = put_premium * 100
            total_cost = stock_cost + put_cost
            available_capital = self.current_capital * \
                self.parameters['max_position_size']

            if total_cost > available_capital:
                signal['reason'] = f'Insufficient capital: need ${total_cost:.2f}, have ${available_capital:.2f}'
                return signal

            # Calculate protection level
            protection_price = selected_put['strike']
            protection_level = protection_price / current_price

            if protection_level < self.parameters['protection_level']:
                signal['reason'] = f'Protection level too low: {protection_level:.1%}'
                return signal

            # Generate buy signal
            signal['action'] = 'enter'
            signal['reason'] = f'Protective put opportunity: {selected_put["strike"]} strike, ${put_premium:.2f} premium'
            signal['strength'] = min(
                volatility / self.parameters['volatility_threshold'], 2.0)
            signal['put_option'] = selected_put

        except Exception as e:
            logger.error(f"Error generating protective put signal: {e}")
            signal['reason'] = f'Error: {str(e)}'

        return signal

    def _select_put_strike(self, puts_data: pd.DataFrame, current_price: float) -> Optional[Dict]:
        """Select the appropriate put strike based on strategy parameters."""

        if self.parameters['strike_selection'] == 'atm':
            # Find closest to at-the-money
            puts_data['strike_diff'] = abs(puts_data['strike'] - current_price)
            best_put = puts_data.loc[puts_data['strike_diff'].idxmin()]

        elif self.parameters['strike_selection'] == 'otm':
            # Find out-of-the-money puts (below current price)
            otm_target = current_price * \
                (1 - self.parameters['otm_percentage'])
            otm_puts = puts_data[puts_data['strike'] <= otm_target]

            if otm_puts.empty:
                return None

            # Select the closest to our target (highest strike below target)
            best_put = otm_puts.loc[otm_puts['strike'].idxmax()]

        elif self.parameters['strike_selection'] == 'itm':
            # Find in-the-money puts (above current price)
            itm_puts = puts_data[puts_data['strike'] > current_price]

            if itm_puts.empty:
                return None

            # Select the lowest strike that's still ITM
            best_put = itm_puts.loc[itm_puts['strike'].idxmin()]

        else:
            return None

        return best_put.to_dict()

    def enter_trade(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime,
        signal: Dict[str, any]
    ) -> Optional[Trade]:
        """
        Enter a protective put trade.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date
            signal: Signal information

        Returns:
            Trade object if successful, None otherwise
        """
        if signal['action'] != 'enter' or signal['put_option'] is None:
            return None

        try:
            put_option = signal['put_option']
            stock_price = signal['stock_price']

            # Create new trade
            trade = Trade(strategy_name=self.name, entry_date=current_date)

            # Calculate position size (number of contracts)
            put_premium = put_option.get('ask', put_option.get('lastPrice', 0))
            stock_cost_per_contract = stock_price * 100
            put_cost_per_contract = put_premium * 100
            total_cost_per_contract = stock_cost_per_contract + put_cost_per_contract

            available_capital = self.current_capital * \
                self.parameters['max_position_size']
            max_contracts = int(available_capital / total_cost_per_contract)

            if max_contracts < 1:
                logger.warning("Insufficient capital for protective put trade")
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

            # Buy put option
            put_strike = put_option['strike']
            put_expiration = pd.to_datetime(put_option['expiration'])
            put_volatility = put_option.get('impliedVolatility', 0.25)

            put_commission = self.calculate_commission(
                Position('', 'put', 0, current_date,
                         position_size, put_premium, current_date)
            )

            put_position = Position(
                symbol=self.symbol,
                option_type='put',
                strike=put_strike,
                expiration=put_expiration,
                quantity=position_size,  # Positive for long position
                entry_price=put_premium,
                entry_date=current_date,
                volatility=put_volatility,
                commission=put_commission
            )

            # Add positions to trade
            trade.add_position(stock_position)
            trade.add_position(put_position)

            # Update capital (subtract total cost including commissions)
            stock_cost = stock_shares * stock_price
            put_cost = position_size * put_premium * 100
            total_commission = stock_commission + put_commission

            total_cost = stock_cost + put_cost + total_commission
            self.update_capital(-total_cost)

            # Add to trades list
            self.trades.append(trade)

            logger.info(
                f"Entered protective put trade: {position_size} contracts at ${put_strike} strike")

            return trade

        except Exception as e:
            logger.error(f"Error entering protective put trade: {e}")
            return None

    def exit_conditions_met(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Check if exit conditions are met for protective put trade.

        Args:
            trade: Trade to check
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if exit conditions are met
        """
        try:
            # Find the stock and put positions
            stock_position = None
            put_position = None

            for pos in trade.positions:
                if pos.option_type == 'stock':
                    stock_position = pos
                elif pos.option_type == 'put' and pos.quantity > 0:
                    put_position = pos

            if stock_position is None or put_position is None:
                return True  # Missing positions, exit trade

            # Check expiration
            if current_date >= put_position.expiration:
                return True

            # Get current stock price
            current_stock_data = market_data[market_data.index <= current_date]
            if current_stock_data.empty:
                return True

            current_stock_price = current_stock_data['Close'].iloc[-1]

            # Check profit target on stock
            stock_return = (
                current_stock_price - stock_position.entry_price) / stock_position.entry_price

            if stock_return >= self.parameters['profit_target']:
                return True

            # Check if stock has declined significantly (put is now valuable)
            put_strike = put_position.strike
            if current_stock_price <= put_strike:
                return True  # Exercise put protection

            # Get current put price to check if we should take profits on put
            current_put_data = options_data[
                (options_data['type'] == 'put') &
                (options_data['strike'] == put_position.strike) &
                (pd.to_datetime(
                    options_data['expiration']) == put_position.expiration)
            ]

            if not current_put_data.empty:
                current_put_price = current_put_data.iloc[0].get(
                    'bid', current_put_data.iloc[0].get('lastPrice', 0))

                # If put has gained significant value, consider taking profits
                put_return = (
                    current_put_price - put_position.entry_price) / put_position.entry_price
                if put_return >= 1.0:  # 100% gain on put
                    return True

            # Check if we're close to expiration (within 7 days)
            days_to_expiry = (put_position.expiration - current_date).days
            if days_to_expiry <= 7:
                return True

            return False

        except Exception as e:
            logger.error(f"Error checking protective put exit conditions: {e}")
            return True  # Exit on error

    def exit_trade(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Exit a protective put trade.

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
                    # Decide whether to sell stock or exercise put
                    put_position = None
                    for pos in trade.positions:
                        if pos.option_type == 'put':
                            put_position = pos
                            break

                    if put_position and current_stock_price < put_position.strike:
                        # Exercise put - sell stock at strike price
                        exit_price = put_position.strike
                        logger.info(
                            f"Exercising put - selling stock at ${exit_price}")
                    else:
                        # Sell stock at market price
                        exit_price = current_stock_price

                    exit_commission = self.calculate_commission(position)
                    position.close_position(
                        exit_price, current_date, exit_commission)

                    # Update capital with stock sale proceeds
                    stock_proceeds = position.quantity * exit_price - exit_commission
                    self.update_capital(stock_proceeds)

                elif position.option_type == 'put' and position.quantity > 0:
                    # Sell put option (close long position)
                    current_put_data = options_data[
                        (options_data['type'] == 'put') &
                        (options_data['strike'] == position.strike) &
                        (pd.to_datetime(
                            options_data['expiration']) == position.expiration)
                    ]

                    if not current_put_data.empty:
                        current_put_price = current_put_data.iloc[0].get(
                            'bid', current_put_data.iloc[0].get('lastPrice', 0))
                    else:
                        # If put expired or can't find price
                        if current_date >= position.expiration:
                            # Put expired - check intrinsic value
                            intrinsic_value = max(
                                position.strike - current_stock_price, 0)
                            current_put_price = intrinsic_value
                        else:
                            current_put_price = 0.01

                    exit_commission = self.calculate_commission(position)
                    position.close_position(
                        current_put_price, current_date, exit_commission)

                    # Update capital with put sale proceeds
                    put_proceeds = position.quantity * current_put_price * 100 - exit_commission
                    self.update_capital(put_proceeds)

                total_pnl += position.get_pnl()

            # Close the trade
            trade.close_trade(current_date)

            logger.info(
                f"Exited protective put trade with P&L: ${total_pnl:.2f}")

            return True

        except Exception as e:
            logger.error(f"Error exiting protective put trade: {e}")
            return False

    def get_max_loss(self, trade: Trade) -> float:
        """Calculate maximum loss for a protective put trade."""
        stock_position = None
        put_position = None

        for pos in trade.positions:
            if pos.option_type == 'stock':
                stock_position = pos
            elif pos.option_type == 'put':
                put_position = pos

        if not stock_position or not put_position:
            return 0.0

        # Max loss = stock cost - put strike + put premium
        stock_cost = stock_position.quantity * stock_position.entry_price
        put_strike_value = stock_position.quantity * put_position.strike
        put_premium_paid = put_position.quantity * put_position.entry_price * 100

        max_loss = stock_cost - put_strike_value + put_premium_paid
        return max_loss

    def get_max_profit(self, trade: Trade) -> float:
        """Calculate maximum profit for a protective put trade (unlimited upside)."""
        # Protective put has unlimited upside potential (minus put premium)
        return float('inf')

    def calculate_break_even(self, trade: Trade) -> float:
        """Calculate break-even price for a protective put trade."""
        stock_position = None
        put_position = None

        for pos in trade.positions:
            if pos.option_type == 'stock':
                stock_position = pos
            elif pos.option_type == 'put':
                put_position = pos

        if not stock_position or not put_position:
            return 0.0

        # Break-even = stock entry price + put premium per share
        put_premium_per_share = put_position.entry_price
        break_even = stock_position.entry_price + put_premium_per_share

        return break_even

