"""
Long Straddle strategy implementation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
from .base_strategy import BaseStrategy, Position, Trade
import logging

logger = logging.getLogger(__name__)


class Straddle(BaseStrategy):
    """
    Long Straddle strategy: Buy call and put at same strike and expiration.

    This strategy involves:
    1. Buying a call option
    2. Buying a put option at the same strike price and expiration
    3. Profiting from large price movements in either direction
    4. Losing money if the stock stays near the strike price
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
        Initialize Long Straddle strategy.

        Args:
            symbol: Underlying symbol
            initial_capital: Initial capital
            commission_per_contract: Commission per options contract
            commission_per_share: Commission per share
            **kwargs: Additional strategy parameters
        """
        super().__init__(
            name="Long Straddle",
            symbol=symbol,
            initial_capital=initial_capital,
            commission_per_contract=commission_per_contract,
            commission_per_share=commission_per_share
        )

        # Default parameters
        default_params = {
            'strike_selection': 'atm',      # 'atm' primarily, 'otm' for cheaper straddles
            'dte_min': 30,                  # Minimum days to expiration
            'dte_max': 45,                  # Maximum days to expiration
            'max_position_size': 0.10,      # Maximum 10% of capital per trade
            'profit_target': 0.50,          # 50% profit target
            'stop_loss': 0.50,              # 50% stop loss
            'volatility_threshold': 0.20,   # Minimum implied volatility
            'volatility_expansion_target': 0.30,  # Target volatility for entry
            'max_total_premium': 0.08,      # Maximum 8% of stock price for total premium
            'min_volume': 20,               # Minimum option volume for each leg
            'min_open_interest': 100,       # Minimum open interest for each leg
            'earnings_buffer_days': 7,      # Days before/after earnings to avoid
            'time_decay_exit_days': 14,     # Exit if within this many days of expiration
            'delta_neutral_tolerance': 0.10,  # Tolerance for delta neutrality
            'vega_threshold': 0.15          # Minimum vega for volatility plays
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
        Generate long straddle signals.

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
            'put_option': None,
            'stock_price': None,
            'implied_volatility': None,
            'expected_move': None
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
                signal['reason'] = 'Already have active straddle position'
                return signal

            # Calculate historical volatility
            if len(current_stock_data) >= 30:
                recent_data = current_stock_data.tail(30)
                returns = recent_data['Close'].pct_change().dropna()
                historical_vol = returns.std() * np.sqrt(252)
            else:
                historical_vol = 0.25  # Default assumption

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

            # Find suitable strike price and expiration
            straddle_candidates = self._find_straddle_candidates(
                filtered_options, current_price)

            if not straddle_candidates:
                signal['reason'] = 'No suitable straddle candidates found'
                return signal

            # Evaluate each candidate
            best_candidate = self._evaluate_straddle_candidates(
                straddle_candidates, current_price, historical_vol
            )

            if best_candidate is None:
                signal['reason'] = 'No candidate met all criteria'
                return signal

            call_option, put_option, total_premium, avg_iv = best_candidate

            # Check volatility conditions
            if avg_iv < self.parameters['volatility_threshold']:
                signal['reason'] = f'Implied volatility too low: {avg_iv:.1%}'
                return signal

            # Check if IV is expanding (good for straddles)
            iv_expansion_signal = avg_iv >= self.parameters['volatility_expansion_target']

            # Check premium cost relative to stock price
            premium_percentage = total_premium / current_price
            if premium_percentage > self.parameters['max_total_premium']:
                signal['reason'] = f'Total premium too expensive: {premium_percentage:.1%}'
                return signal

            # Check if we have enough capital
            total_cost = total_premium * 100  # Options multiplier
            available_capital = self.current_capital * \
                self.parameters['max_position_size']

            if total_cost > available_capital:
                signal['reason'] = f'Insufficient capital: need ${total_cost:.2f}, have ${available_capital:.2f}'
                return signal

            # Calculate expected move (straddle break-even range)
            expected_move = total_premium / current_price
            signal['expected_move'] = expected_move

            # Generate signal strength based on multiple factors
            volatility_score = min(
                avg_iv / self.parameters['volatility_expansion_target'], 2.0)
            expansion_score = 1.5 if iv_expansion_signal else 1.0
            cost_score = max(2.0 - (premium_percentage /
                             self.parameters['max_total_premium']), 0.5)

            signal_strength = (volatility_score *
                               expansion_score * cost_score) / 3.0

            # Generate buy signal
            signal['action'] = 'enter'
            signal['reason'] = f'Straddle opportunity: {call_option["strike"]} strike, ${total_premium:.2f} total premium, {avg_iv:.1%} IV'
            signal['strength'] = signal_strength
            signal['call_option'] = call_option
            signal['put_option'] = put_option
            signal['implied_volatility'] = avg_iv

        except Exception as e:
            logger.error(f"Error generating straddle signal: {e}")
            signal['reason'] = f'Error: {str(e)}'

        return signal

    def _find_straddle_candidates(
        self,
        options_data: pd.DataFrame,
        current_price: float
    ) -> List[Dict]:
        """Find potential straddle candidates (call and put pairs)."""
        candidates = []

        # Group by expiration and strike
        grouped = options_data.groupby(['expiration', 'strike'])

        for (expiration, strike), group in grouped:
            # Must have both call and put
            calls = group[group['type'] == 'call']
            puts = group[group['type'] == 'put']

            if calls.empty or puts.empty:
                continue

            call = calls.iloc[0]
            put = puts.iloc[0]

            # Check liquidity requirements
            if (call.get('volume', 0) < self.parameters['min_volume'] or
                put.get('volume', 0) < self.parameters['min_volume'] or
                call.get('openInterest', 0) < self.parameters['min_open_interest'] or
                    put.get('openInterest', 0) < self.parameters['min_open_interest']):
                continue

            # For ATM straddles, prefer strikes close to current price
            if self.parameters['strike_selection'] == 'atm':
                strike_distance = abs(strike - current_price) / current_price
                if strike_distance > 0.05:  # More than 5% away from ATM
                    continue

            candidates.append({
                'call': call.to_dict(),
                'put': put.to_dict(),
                'strike': strike,
                'expiration': expiration,
                'strike_distance': abs(strike - current_price) / current_price
            })

        return candidates

    def _evaluate_straddle_candidates(
        self,
        candidates: List[Dict],
        current_price: float,
        historical_vol: float
    ) -> Optional[tuple]:
        """Evaluate straddle candidates and return the best one."""
        best_candidate = None
        best_score = 0.0

        for candidate in candidates:
            try:
                call = candidate['call']
                put = candidate['put']

                # Get option prices
                call_price = call.get('ask', call.get('lastPrice', 0))
                put_price = put.get('ask', put.get('lastPrice', 0))

                if call_price <= 0 or put_price <= 0:
                    continue

                total_premium = call_price + put_price

                # Get implied volatilities
                call_iv = call.get('impliedVolatility', 0)
                put_iv = put.get('impliedVolatility', 0)

                if call_iv <= 0 or put_iv <= 0:
                    continue

                avg_iv = (call_iv + put_iv) / 2

                # Check vega requirements
                call_vega = call.get('vega', 0)
                put_vega = put.get('vega', 0)
                total_vega = abs(call_vega) + abs(put_vega)

                if total_vega < self.parameters['vega_threshold']:
                    continue

                # Check delta neutrality (straddle should be roughly delta neutral)
                call_delta = call.get('delta', 0.5)
                put_delta = put.get('delta', -0.5)
                net_delta = abs(call_delta + put_delta)

                if net_delta > self.parameters['delta_neutral_tolerance']:
                    continue

                # Calculate score based on multiple factors
                iv_score = avg_iv / \
                    self.parameters['volatility_expansion_target']
                vega_score = min(
                    total_vega / self.parameters['vega_threshold'], 2.0)
                cost_score = max(2.0 - (total_premium / current_price) /
                                 self.parameters['max_total_premium'], 0.5)
                delta_score = max(
                    2.0 - (net_delta / self.parameters['delta_neutral_tolerance']), 1.0)
                liquidity_score = min((call.get(
                    'volume', 0) + put.get('volume', 0)) / (2 * self.parameters['min_volume']), 2.0)

                total_score = (iv_score + vega_score + cost_score +
                               delta_score + liquidity_score) / 5.0

                if total_score > best_score:
                    best_score = total_score
                    best_candidate = (call, put, total_premium, avg_iv)

            except Exception as e:
                logger.warning(f"Error evaluating straddle candidate: {e}")
                continue

        return best_candidate

    def enter_trade(
        self,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime,
        signal: Dict[str, any]
    ) -> Optional[Trade]:
        """
        Enter a long straddle trade.

        Args:
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date
            signal: Signal information

        Returns:
            Trade object if successful, None otherwise
        """
        if signal['action'] != 'enter' or signal['call_option'] is None or signal['put_option'] is None:
            return None

        try:
            call_option = signal['call_option']
            put_option = signal['put_option']

            # Create new trade
            trade = Trade(strategy_name=self.name, entry_date=current_date)

            # Calculate position size (number of contracts)
            call_price = call_option.get(
                'ask', call_option.get('lastPrice', 0))
            put_price = put_option.get('ask', put_option.get('lastPrice', 0))
            total_premium = call_price + put_price

            total_cost_per_contract = total_premium * 100
            available_capital = self.current_capital * \
                self.parameters['max_position_size']
            max_contracts = int(available_capital / total_cost_per_contract)

            if max_contracts < 1:
                logger.warning("Insufficient capital for straddle trade")
                return None

            position_size = max_contracts

            # Buy call option
            call_commission = self.calculate_commission(
                Position('', 'call', 0, current_date,
                         position_size, call_price, current_date)
            )

            call_position = Position(
                symbol=self.symbol,
                option_type='call',
                strike=call_option['strike'],
                expiration=pd.to_datetime(call_option['expiration']),
                quantity=position_size,  # Positive for long position
                entry_price=call_price,
                entry_date=current_date,
                volatility=call_option.get('impliedVolatility', 0.25),
                commission=call_commission
            )

            # Buy put option
            put_commission = self.calculate_commission(
                Position('', 'put', 0, current_date,
                         position_size, put_price, current_date)
            )

            put_position = Position(
                symbol=self.symbol,
                option_type='put',
                strike=put_option['strike'],
                expiration=pd.to_datetime(put_option['expiration']),
                quantity=position_size,  # Positive for long position
                entry_price=put_price,
                entry_date=current_date,
                volatility=put_option.get('impliedVolatility', 0.25),
                commission=put_commission
            )

            # Add positions to trade
            trade.add_position(call_position)
            trade.add_position(put_position)

            # Update capital (subtract total cost including commissions)
            total_cost = position_size * total_premium * 100
            total_commission = call_commission + put_commission

            self.update_capital(-(total_cost + total_commission))

            # Add to trades list
            self.trades.append(trade)

            logger.info(
                f"Entered long straddle trade: {position_size} contracts at ${call_option['strike']} strike")

            return trade

        except Exception as e:
            logger.error(f"Error entering straddle trade: {e}")
            return None

    def exit_conditions_met(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Check if exit conditions are met for straddle trade.

        Args:
            trade: Trade to check
            market_data: Historical market data
            options_data: Options chain data
            current_date: Current date

        Returns:
            True if exit conditions are met
        """
        try:
            # Find call and put positions
            call_position = None
            put_position = None

            for pos in trade.positions:
                if pos.option_type == 'call':
                    call_position = pos
                elif pos.option_type == 'put':
                    put_position = pos

            if call_position is None or put_position is None:
                return True  # Missing positions, exit trade

            # Check expiration
            if current_date >= call_position.expiration:
                return True

            # Check time decay exit condition
            days_to_expiry = (call_position.expiration - current_date).days
            if days_to_expiry <= self.parameters['time_decay_exit_days']:
                return True

            # Get current option prices
            call_data = options_data[
                (options_data['type'] == 'call') &
                (options_data['strike'] == call_position.strike) &
                (pd.to_datetime(
                    options_data['expiration']) == call_position.expiration)
            ]

            put_data = options_data[
                (options_data['type'] == 'put') &
                (options_data['strike'] == put_position.strike) &
                (pd.to_datetime(
                    options_data['expiration']) == put_position.expiration)
            ]

            if call_data.empty or put_data.empty:
                return True  # Can't find current prices, exit

            current_call_price = call_data.iloc[0].get(
                'bid', call_data.iloc[0].get('lastPrice', 0))
            current_put_price = put_data.iloc[0].get(
                'bid', put_data.iloc[0].get('lastPrice', 0))

            current_total_value = current_call_price + current_put_price
            entry_total_cost = call_position.entry_price + put_position.entry_price

            # Check profit target
            profit_pct = (current_total_value -
                          entry_total_cost) / entry_total_cost

            if profit_pct >= self.parameters['profit_target']:
                return True

            # Check stop loss
            if profit_pct <= -self.parameters['stop_loss']:
                return True

            return False

        except Exception as e:
            logger.error(f"Error checking straddle exit conditions: {e}")
            return True  # Exit on error

    def exit_trade(
        self,
        trade: Trade,
        market_data: pd.DataFrame,
        options_data: pd.DataFrame,
        current_date: datetime
    ) -> bool:
        """
        Exit a straddle trade.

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

            for position in trade.positions:
                if position.option_type == 'call':
                    # Sell call option
                    current_call_data = options_data[
                        (options_data['type'] == 'call') &
                        (options_data['strike'] == position.strike) &
                        (pd.to_datetime(
                            options_data['expiration']) == position.expiration)
                    ]

                    if not current_call_data.empty:
                        current_call_price = current_call_data.iloc[0].get(
                            'bid', current_call_data.iloc[0].get('lastPrice', 0))
                    else:
                        # Calculate intrinsic value if expired
                        current_stock_data = market_data[market_data.index <= current_date]
                        if not current_stock_data.empty:
                            current_stock_price = current_stock_data['Close'].iloc[-1]
                            intrinsic_value = max(
                                current_stock_price - position.strike, 0)
                            current_call_price = intrinsic_value
                        else:
                            current_call_price = 0.01

                    exit_commission = self.calculate_commission(position)
                    position.close_position(
                        current_call_price, current_date, exit_commission)

                    # Update capital with call sale proceeds
                    call_proceeds = position.quantity * current_call_price * 100 - exit_commission
                    self.update_capital(call_proceeds)

                elif position.option_type == 'put':
                    # Sell put option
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
                        # Calculate intrinsic value if expired
                        current_stock_data = market_data[market_data.index <= current_date]
                        if not current_stock_data.empty:
                            current_stock_price = current_stock_data['Close'].iloc[-1]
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

            logger.info(f"Exited straddle trade with P&L: ${total_pnl:.2f}")

            return True

        except Exception as e:
            logger.error(f"Error exiting straddle trade: {e}")
            return False

    def get_max_loss(self, trade: Trade) -> float:
        """Calculate maximum loss for a straddle trade."""
        # Max loss is the total premium paid
        total_premium = sum(pos.entry_price for pos in trade.positions)
        total_contracts = max(pos.quantity for pos in trade.positions)

        max_loss = total_premium * total_contracts * 100
        return max_loss

    def get_max_profit(self, trade: Trade) -> float:
        """Calculate maximum profit for a straddle trade (unlimited)."""
        return float('inf')

    def calculate_break_even_points(self, trade: Trade) -> tuple:
        """Calculate break-even points for a straddle trade."""
        call_position = None
        put_position = None

        for pos in trade.positions:
            if pos.option_type == 'call':
                call_position = pos
            elif pos.option_type == 'put':
                put_position = pos

        if not call_position or not put_position:
            return (0.0, 0.0)

        strike = call_position.strike  # Same for both call and put
        total_premium = call_position.entry_price + put_position.entry_price

        # Upper break-even = strike + total premium
        # Lower break-even = strike - total premium
        upper_be = strike + total_premium
        lower_be = strike - total_premium

        return (lower_be, upper_be)

