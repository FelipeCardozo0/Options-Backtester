"""
Iron Condor strategy implementation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
from .base_strategy import BaseStrategy, Position, Trade
import logging

logger = logging.getLogger(__name__)


class IronCondor(BaseStrategy):
    """
    Iron Condor strategy: Sell call spread + sell put spread.

    This strategy involves:
    1. Selling an out-of-the-money call spread
    2. Selling an out-of-the-money put spread
    3. Profiting when the stock stays within the spread range
    4. Limited profit and limited risk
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
        Initialize Iron Condor strategy.

        Args:
            symbol: Underlying symbol
            initial_capital: Initial capital
            commission_per_contract: Commission per options contract
            commission_per_share: Commission per share
            **kwargs: Additional strategy parameters
        """
        super().__init__(
            name="Iron Condor",
            symbol=symbol,
            initial_capital=initial_capital,
            commission_per_contract=commission_per_contract,
            commission_per_share=commission_per_share
        )

        # Default parameters
        default_params = {
            # Width of each spread (in strike price)
            'wing_width': 10.0,
            'otm_percentage': 0.10,         # How far OTM to place the spreads
            'dte_min': 30,                  # Minimum days to expiration
            'dte_max': 45,                  # Maximum days to expiration
            'max_position_size': 0.15,      # Maximum 15% of capital per trade
            'profit_target': 0.50,          # 50% profit target
            'stop_loss': 2.0,               # 200% stop loss (max loss)
            'max_volatility': 0.30,         # Maximum implied volatility
            'min_credit': 2.00,             # Minimum credit to receive
            'min_volume': 10,               # Minimum option volume per leg
            'min_open_interest': 50,        # Minimum open interest per leg
            'delta_threshold': 0.15,        # Maximum delta for short options
            'probability_target': 0.70,     # Target probability of profit
            'time_decay_exit_days': 7       # Exit if within this many days of expiration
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
        Generate iron condor signals.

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
            'condor_legs': None,
            'stock_price': None,
            'implied_volatility': None,
            'expected_credit': None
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
                signal['reason'] = 'Already have active iron condor position'
                return signal

            # Calculate recent volatility and trend
            if len(current_stock_data) >= 20:
                recent_data = current_stock_data.tail(20)
                returns = recent_data['Close'].pct_change().dropna()
                historical_vol = returns.std() * np.sqrt(252)

                # Check for low volatility environment (good for iron condors)
                if historical_vol > self.parameters['max_volatility']:
                    signal['reason'] = f'Volatility too high: {historical_vol:.1%}'
                    return signal

            # Filter options by expiration range
            options_data['expiration_date'] = pd.to_datetime(
                options_data['expiration'])
            options_data['dte'] = (
                options_data['expiration_date'] - current_date).dt.days

            filtered_options = options_data[
                (options_data['dte'] >= self.parameters['dte_min']) &
                (options_data['dte'] <= self.parameters['dte_max'])
            ]

            if filtered_options.empty:
                signal['reason'] = 'No options within DTE range'
                return signal

            # Find suitable iron condor structure
            condor_structure = self._find_iron_condor_structure(
                filtered_options, current_price)

            if condor_structure is None:
                signal['reason'] = 'No suitable iron condor structure found'
                return signal

            short_put, long_put, short_call, long_call, net_credit, avg_iv = condor_structure

            # Check minimum credit requirement
            if net_credit < self.parameters['min_credit']:
                signal['reason'] = f'Credit too low: ${net_credit:.2f}'
                return signal

            # Check volatility conditions
            if avg_iv > self.parameters['max_volatility']:
                signal['reason'] = f'Implied volatility too high: {avg_iv:.1%}'
                return signal

            # Check delta requirements for short options
            short_put_delta = abs(short_put.get('delta', 0))
            short_call_delta = abs(short_call.get('delta', 0))

            if (short_put_delta > self.parameters['delta_threshold'] or
                    short_call_delta > self.parameters['delta_threshold']):
                signal['reason'] = 'Short options delta too high'
                return signal

            # Check if we have enough capital (margin requirement)
            wing_width = self.parameters['wing_width']
            max_loss_per_contract = wing_width * 100 - net_credit * 100

            available_capital = self.current_capital * \
                self.parameters['max_position_size']
            max_contracts = int(available_capital / max_loss_per_contract)

            if max_contracts < 1:
                signal['reason'] = f'Insufficient capital for margin requirement'
                return signal

            # Calculate probability of profit (simplified)
            put_strike_distance = abs(
                short_put['strike'] - current_price) / current_price
            call_strike_distance = abs(
                short_call['strike'] - current_price) / current_price

            prob_of_profit = min(put_strike_distance +
                                 call_strike_distance, 0.80)

            if prob_of_profit < self.parameters['probability_target']:
                signal['reason'] = f'Probability of profit too low: {prob_of_profit:.1%}'
                return signal

            # Generate signal strength
            volatility_score = max(
                2.0 - (avg_iv / self.parameters['max_volatility']), 0.5)
            credit_score = min(net_credit / self.parameters['min_credit'], 2.0)
            probability_score = min(
                prob_of_profit / self.parameters['probability_target'], 1.5)

            signal_strength = (volatility_score +
                               credit_score + probability_score) / 3.0

            # Generate sell signal (we're selling the iron condor)
            signal['action'] = 'enter'
            signal['reason'] = f'Iron condor opportunity: ${net_credit:.2f} credit, {prob_of_profit:.1%} PoP'
            signal['strength'] = signal_strength
            signal['condor_legs'] = {
                'short_put': short_put,
                'long_put': long_put,
                'short_call': short_call,
                'long_call': long_call
            }
            signal['implied_volatility'] = avg_iv
            signal['expected_credit'] = net_credit

        except Exception as e:
            logger.error(f"Error generating iron condor signal: {e}")
            signal['reason'] = f'Error: {str(e)}'

        return signal

    def _find_iron_condor_structure(
        self,
        options_data: pd.DataFrame,
        current_price: float
    ) -> Optional[tuple]:
        """Find suitable iron condor structure."""

        wing_width = self.parameters['wing_width']
        otm_distance = current_price * self.parameters['otm_percentage']

        # Target strikes
        short_put_target = current_price - otm_distance
        long_put_target = short_put_target - wing_width
        short_call_target = current_price + otm_distance
        long_call_target = short_call_target + wing_width

        # Group by expiration
        for expiration, exp_group in options_data.groupby('expiration'):
            try:
                # Separate calls and puts
                calls = exp_group[exp_group['type'] == 'call']
                puts = exp_group[exp_group['type'] == 'put']

                if calls.empty or puts.empty:
                    continue

                # Find closest strikes to our targets
                short_put = self._find_closest_strike(
                    puts, short_put_target, 'below')
                long_put = self._find_closest_strike(
                    puts, long_put_target, 'below')
                short_call = self._find_closest_strike(
                    calls, short_call_target, 'above')
                long_call = self._find_closest_strike(
                    calls, long_call_target, 'above')

                if any(opt is None for opt in [short_put, long_put, short_call, long_call]):
                    continue

                # Check liquidity for all legs
                if not self._check_liquidity([short_put, long_put, short_call, long_call]):
                    continue

                # Calculate net credit
                short_put_credit = short_put.get(
                    'bid', short_put.get('lastPrice', 0))
                long_put_cost = long_put.get(
                    'ask', long_put.get('lastPrice', 0))
                short_call_credit = short_call.get(
                    'bid', short_call.get('lastPrice', 0))
                long_call_cost = long_call.get(
                    'ask', long_call.get('lastPrice', 0))

                net_credit = short_put_credit - long_put_cost + short_call_credit - long_call_cost

                if net_credit <= 0:
                    continue

                # Calculate average implied volatility
                ivs = []
                for opt in [short_put, long_put, short_call, long_call]:
                    iv = opt.get('impliedVolatility', 0)
                    if iv > 0:
                        ivs.append(iv)

                if not ivs:
                    continue

                avg_iv = sum(ivs) / len(ivs)

                return (short_put, long_put, short_call, long_call, net_credit, avg_iv)

            except Exception as e:
                logger.warning(
                    f"Error evaluating iron condor for expiration {expiration}: {e}")
                continue

        return None

    def _find_closest_strike(
        self,
        options_df: pd.DataFrame,
        target_strike: float,
        direction: str
    ) -> Optional[Dict]:
        """Find the closest strike in the specified direction."""

        if direction == 'below':
            candidates = options_df[options_df['strike'] <= target_strike]
            if candidates.empty:
                return None
            best_option = candidates.loc[candidates['strike'].idxmax()]
        elif direction == 'above':
            candidates = options_df[options_df['strike'] >= target_strike]
            if candidates.empty:
                return None
            best_option = candidates.loc[candidates['strike'].idxmin()]
        else:
            # Closest regardless of direction
            options_df['strike_diff'] = abs(
                options_df['strike'] - target_strike)
            best_option = options_df.loc[options_df['strike_diff'].idxmin()]

        return best_option.to_dict()

    def _check_liquidity(self, options_list: List[Dict]) -> bool:
        """Check if all options meet liquidity requirements."""
        for option in options_list:
            volume = option.get('volume', 0)
            open_interest = option.get('openInterest', 0)

            if (volume < self.parameters['min_volume'] or
                    open_interest < self.parameters['min_open_interest']):
                return False

        return True

    def enter_trade(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime,
        signal: Dict[str, any]
    ) -> Optional[Trade]:
        """
        Enter an iron condor trade.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date
            signal: Signal information

        Returns:
            Trade object if successful, None otherwise
        """
        if signal['action'] != 'enter' or signal['condor_legs'] is None:
            return None

        try:
            legs = signal['condor_legs']
            expected_credit = signal['expected_credit']

            # Create new trade
            trade = Trade(strategy_name=self.name, entry_date=current_date)

            # Calculate position size
            wing_width = self.parameters['wing_width']
            max_loss_per_contract = wing_width * 100 - expected_credit * 100

            available_capital = self.current_capital * \
                self.parameters['max_position_size']
            max_contracts = int(available_capital / max_loss_per_contract)

            if max_contracts < 1:
                logger.warning("Insufficient capital for iron condor trade")
                return None

            position_size = max_contracts

            # Create positions for each leg
            positions_data = [
                ('short_put', legs['short_put'], -position_size),  # Sell put
                ('long_put', legs['long_put'], position_size),     # Buy put
                ('short_call', legs['short_call'], -
                 position_size),  # Sell call
                ('long_call', legs['long_call'], position_size)    # Buy call
            ]

            total_credit = 0.0
            total_commission = 0.0

            for leg_name, option_data, quantity in positions_data:
                # Determine price based on position direction
                if quantity > 0:  # Buying
                    price = option_data.get(
                        'ask', option_data.get('lastPrice', 0))
                    total_credit -= abs(quantity) * price * 100
                else:  # Selling
                    price = option_data.get(
                        'bid', option_data.get('lastPrice', 0))
                    total_credit += abs(quantity) * price * 100

                commission = self.calculate_commission(
                    Position('', option_data['type'], 0, current_date, abs(
                        quantity), price, current_date)
                )
                total_commission += commission

                position = Position(
                    symbol=self.symbol,
                    option_type=option_data['type'],
                    strike=option_data['strike'],
                    expiration=pd.to_datetime(option_data['expiration']),
                    quantity=quantity,
                    entry_price=price,
                    entry_date=current_date,
                    volatility=option_data.get('impliedVolatility', 0.25),
                    commission=commission
                )

                trade.add_position(position)

            # Update capital (add net credit received, subtract commissions)
            net_credit_received = total_credit - total_commission
            self.update_capital(net_credit_received)

            # Add to trades list
            self.trades.append(trade)

            logger.info(
                f"Entered iron condor trade: {position_size} contracts, ${net_credit_received:.2f} net credit")

            return trade

        except Exception as e:
            logger.error(f"Error entering iron condor trade: {e}")
            return None

    def exit_conditions_met(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Check if exit conditions are met for iron condor trade.

        Args:
            trade: Trade to check
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if exit conditions are met
        """
        try:
            # Check expiration
            expiration_date = trade.positions[0].expiration
            if current_date >= expiration_date:
                return True

            # Check time decay exit condition
            days_to_expiry = (expiration_date - current_date).days
            if days_to_expiry <= self.parameters['time_decay_exit_days']:
                return True

            # Get current stock price
            current_stock_data = market_data[market_data.index <= current_date]
            if current_stock_data.empty:
                return True

            current_stock_price = current_stock_data['Close'].iloc[-1]

            # Check if stock has moved outside the profitable range
            short_put_strike = None
            short_call_strike = None

            for pos in trade.positions:
                if pos.option_type == 'put' and pos.quantity < 0:
                    short_put_strike = pos.strike
                elif pos.option_type == 'call' and pos.quantity < 0:
                    short_call_strike = pos.strike

            if short_put_strike is None or short_call_strike is None:
                return True

            # If stock is outside the short strikes, consider exiting
            if current_stock_price <= short_put_strike or current_stock_price >= short_call_strike:
                return True

            # Calculate current value of the iron condor
            current_value = self._calculate_current_condor_value(
                trade, options_data)

            if current_value is None:
                return True  # Can't calculate current value, exit

            # Calculate P&L
            entry_credit = sum(
                pos.entry_price * pos.quantity for pos in trade.positions if pos.quantity < 0)
            entry_cost = sum(pos.entry_price * abs(pos.quantity)
                             for pos in trade.positions if pos.quantity > 0)
            entry_net_credit = entry_credit - entry_cost

            current_net_cost = current_value
            pnl = entry_net_credit - current_net_cost
            pnl_percentage = pnl / \
                abs(entry_net_credit) if entry_net_credit != 0 else 0

            # Check profit target
            if pnl_percentage >= self.parameters['profit_target']:
                return True

            # Check stop loss
            if pnl_percentage <= -self.parameters['stop_loss']:
                return True

            return False

        except Exception as e:
            logger.error(f"Error checking iron condor exit conditions: {e}")
            return True  # Exit on error

    def _calculate_current_condor_value(
        self,
        trade: Trade,
        options_data: pd.DataFrame
    ) -> Optional[float]:
        """Calculate current value of the iron condor."""
        try:
            total_value = 0.0

            for position in trade.positions:
                # Find current option price
                current_option_data = options_data[
                    (options_data['type'] == position.option_type) &
                    (options_data['strike'] == position.strike) &
                    (pd.to_datetime(
                        options_data['expiration']) == position.expiration)
                ]

                if current_option_data.empty:
                    return None

                if position.quantity > 0:  # Long position - use bid to sell
                    current_price = current_option_data.iloc[0].get(
                        'bid', current_option_data.iloc[0].get('lastPrice', 0))
                else:  # Short position - use ask to buy back
                    current_price = current_option_data.iloc[0].get(
                        'ask', current_option_data.iloc[0].get('lastPrice', 0))

                # For short positions, we need to buy back (negative cash flow)
                # For long positions, we can sell (positive cash flow)
                if position.quantity > 0:
                    total_value += position.quantity * current_price * 100
                else:
                    total_value -= abs(position.quantity) * current_price * 100

            return total_value

        except Exception as e:
            logger.error(f"Error calculating current condor value: {e}")
            return None

    def exit_trade(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Exit an iron condor trade.

        Args:
            trade: Trade to exit
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if trade was successfully exited
        """
        try:
            total_pnl = 0.0
            total_proceeds = 0.0

            for position in trade.positions:
                # Find current option price
                current_option_data = options_data[
                    (options_data['type'] == position.option_type) &
                    (options_data['strike'] == position.strike) &
                    (pd.to_datetime(
                        options_data['expiration']) == position.expiration)
                ]

                if not current_option_data.empty:
                    if position.quantity > 0:  # Long position - sell at bid
                        current_price = current_option_data.iloc[0].get(
                            'bid', current_option_data.iloc[0].get('lastPrice', 0))
                    else:  # Short position - buy back at ask
                        current_price = current_option_data.iloc[0].get(
                            'ask', current_option_data.iloc[0].get('lastPrice', 0))
                else:
                    # Option expired or not found - calculate intrinsic value
                    current_stock_data = market_data[market_data.index <= current_date]
                    if not current_stock_data.empty:
                        current_stock_price = current_stock_data['Close'].iloc[-1]

                        if position.option_type == 'call':
                            intrinsic_value = max(
                                current_stock_price - position.strike, 0)
                        else:  # put
                            intrinsic_value = max(
                                position.strike - current_stock_price, 0)

                        current_price = intrinsic_value
                    else:
                        current_price = 0.01

                exit_commission = self.calculate_commission(position)
                position.close_position(
                    current_price, current_date, exit_commission)

                # Calculate cash flow
                if position.quantity > 0:  # Long position - selling
                    cash_flow = position.quantity * current_price * 100 - exit_commission
                else:  # Short position - buying back
                    cash_flow = -(abs(position.quantity) *
                                  current_price * 100 + exit_commission)

                total_proceeds += cash_flow
                total_pnl += position.get_pnl()

            # Update capital
            self.update_capital(total_proceeds)

            # Close the trade
            trade.close_trade(current_date)

            logger.info(f"Exited iron condor trade with P&L: ${total_pnl:.2f}")

            return True

        except Exception as e:
            logger.error(f"Error exiting iron condor trade: {e}")
            return False

    def get_max_loss(self, trade: Trade) -> float:
        """Calculate maximum loss for an iron condor trade."""
        # Max loss = wing width - net credit received
        if not trade.positions:
            return 0.0

        # Find the wing width
        strikes = [pos.strike for pos in trade.positions]
        strikes.sort()

        # Wing width is the difference between adjacent strikes
        wing_width = strikes[1] - strikes[0]  # Should be same for both spreads

        # Calculate net credit received
        net_credit = sum(pos.entry_price * abs(pos.quantity)
                         for pos in trade.positions if pos.quantity < 0)
        net_cost = sum(pos.entry_price * abs(pos.quantity)
                       for pos in trade.positions if pos.quantity > 0)
        net_credit_received = net_credit - net_cost

        max_loss = (wing_width * 100) - (net_credit_received * 100)
        return max_loss

    def get_max_profit(self, trade: Trade) -> float:
        """Calculate maximum profit for an iron condor trade."""
        # Max profit = net credit received
        net_credit = sum(pos.entry_price * abs(pos.quantity)
                         for pos in trade.positions if pos.quantity < 0)
        net_cost = sum(pos.entry_price * abs(pos.quantity)
                       for pos in trade.positions if pos.quantity > 0)
        max_profit = (net_credit - net_cost) * 100

        return max_profit

    def calculate_break_even_points(self, trade: Trade) -> tuple:
        """Calculate break-even points for an iron condor trade."""
        if len(trade.positions) != 4:
            return (0.0, 0.0)

        # Find short strikes and net credit
        short_put_strike = None
        short_call_strike = None

        for pos in trade.positions:
            if pos.option_type == 'put' and pos.quantity < 0:
                short_put_strike = pos.strike
            elif pos.option_type == 'call' and pos.quantity < 0:
                short_call_strike = pos.strike

        if short_put_strike is None or short_call_strike is None:
            return (0.0, 0.0)

        # Calculate net credit
        net_credit = sum(pos.entry_price * abs(pos.quantity)
                         for pos in trade.positions if pos.quantity < 0)
        net_cost = sum(pos.entry_price * abs(pos.quantity)
                       for pos in trade.positions if pos.quantity > 0)
        net_credit_per_share = (net_credit - net_cost)

        # Break-even points
        lower_be = short_put_strike - net_credit_per_share
        upper_be = short_call_strike + net_credit_per_share

        return (lower_be, upper_be)

