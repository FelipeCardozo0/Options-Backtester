"""
Main options calculator that combines pricing models and Greeks calculations.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union, Tuple
from .black_scholes import BlackScholes
from .greeks import GreeksCalculator
import logging

logger = logging.getLogger(__name__)


class OptionsCalculator:
    """
    Main options calculator combining pricing models and Greeks calculations.
    """

    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize the options calculator.

        Args:
            risk_free_rate: Risk-free interest rate
        """
        self.risk_free_rate = risk_free_rate
        self.greeks_calculator = GreeksCalculator()

    def price_option(
        self,
        underlying_price: float,
        strike_price: float,
        expiration_date: Union[str, datetime],
        volatility: float,
        option_type: str,
        dividend_yield: float = 0.0,
        current_date: Optional[datetime] = None
    ) -> Dict[str, float]:
        """
        Price an option and calculate all Greeks.

        Args:
            underlying_price: Current price of underlying asset
            strike_price: Strike price of option
            expiration_date: Expiration date
            volatility: Implied volatility
            option_type: 'call' or 'put'
            dividend_yield: Dividend yield
            current_date: Current date (defaults to today)

        Returns:
            Dictionary with option price and Greeks
        """
        if current_date is None:
            current_date = datetime.now()

        # Convert expiration_date to datetime if string
        if isinstance(expiration_date, str):
            expiration_date = pd.to_datetime(expiration_date)

        # Calculate time to expiration
        time_to_expiry = (expiration_date - current_date).days / 365.25

        if time_to_expiry <= 0:
            # Option has expired
            if option_type.lower() == 'call':
                intrinsic_value = max(underlying_price - strike_price, 0)
            else:
                intrinsic_value = max(strike_price - underlying_price, 0)

            return {
                'option_price': intrinsic_value,
                'delta': 0.0,
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0,
                'rho': 0.0,
                'time_to_expiry': 0.0,
                'intrinsic_value': intrinsic_value,
                'time_value': 0.0
            }

        try:
            # Calculate option price
            option_price = BlackScholes.option_price(
                S=underlying_price,
                K=strike_price,
                T=time_to_expiry,
                r=self.risk_free_rate,
                sigma=volatility,
                option_type=option_type,
                q=dividend_yield
            )

            # Calculate Greeks
            greeks = BlackScholes.calculate_all_greeks(
                S=underlying_price,
                K=strike_price,
                T=time_to_expiry,
                r=self.risk_free_rate,
                sigma=volatility,
                option_type=option_type,
                q=dividend_yield
            )

            # Calculate intrinsic and time value
            if option_type.lower() == 'call':
                intrinsic_value = max(underlying_price - strike_price, 0)
            else:
                intrinsic_value = max(strike_price - underlying_price, 0)

            time_value = option_price - intrinsic_value

            result = {
                'option_price': option_price,
                'time_to_expiry': time_to_expiry,
                'intrinsic_value': intrinsic_value,
                'time_value': time_value,
                **greeks
            }

            return result

        except Exception as e:
            logger.error(f"Error pricing option: {e}")
            raise

    def calculate_implied_volatility(
        self,
        market_price: float,
        underlying_price: float,
        strike_price: float,
        expiration_date: Union[str, datetime],
        option_type: str,
        dividend_yield: float = 0.0,
        current_date: Optional[datetime] = None
    ) -> float:
        """
        Calculate implied volatility from market price.

        Args:
            market_price: Observed market price
            underlying_price: Current price of underlying asset
            strike_price: Strike price of option
            expiration_date: Expiration date
            option_type: 'call' or 'put'
            dividend_yield: Dividend yield
            current_date: Current date (defaults to today)

        Returns:
            Implied volatility
        """
        if current_date is None:
            current_date = datetime.now()

        # Convert expiration_date to datetime if string
        if isinstance(expiration_date, str):
            expiration_date = pd.to_datetime(expiration_date)

        # Calculate time to expiration
        time_to_expiry = (expiration_date - current_date).days / 365.25

        if time_to_expiry <= 0:
            return 0.0

        try:
            implied_vol = BlackScholes.implied_volatility(
                market_price=market_price,
                S=underlying_price,
                K=strike_price,
                T=time_to_expiry,
                r=self.risk_free_rate,
                option_type=option_type,
                q=dividend_yield
            )

            return implied_vol

        except Exception as e:
            logger.error(f"Error calculating implied volatility: {e}")
            return 0.0

    def price_option_chain(
        self,
        underlying_price: float,
        option_chain_data: pd.DataFrame,
        current_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Price an entire option chain.

        Args:
            underlying_price: Current price of underlying asset
            option_chain_data: DataFrame with option chain data
            current_date: Current date (defaults to today)

        Returns:
            DataFrame with theoretical prices and Greeks
        """
        if current_date is None:
            current_date = datetime.now()

        results = []

        for _, option in option_chain_data.iterrows():
            try:
                # Extract option details
                strike = option.get('strike')
                expiration = option.get('expiration')
                option_type = option.get('type', 'call')

                # Use implied volatility if available, otherwise estimate
                if 'impliedVolatility' in option and pd.notna(option['impliedVolatility']):
                    volatility = option['impliedVolatility']
                else:
                    volatility = 0.25  # Default volatility estimate

                dividend_yield = option.get('dividend_yield', 0.0)

                # Price the option
                pricing_result = self.price_option(
                    underlying_price=underlying_price,
                    strike_price=strike,
                    expiration_date=expiration,
                    volatility=volatility,
                    option_type=option_type,
                    dividend_yield=dividend_yield,
                    current_date=current_date
                )

                # Combine original data with pricing results
                result_row = option.to_dict()
                result_row.update(pricing_result)
                result_row['theoretical_price'] = pricing_result['option_price']

                # Add market data if available
                if 'lastPrice' in option:
                    result_row['market_price'] = option['lastPrice']
                    result_row['price_difference'] = option['lastPrice'] - \
                        pricing_result['option_price']

                if 'bid' in option and 'ask' in option:
                    result_row['bid_ask_spread'] = option['ask'] - \
                        option['bid']
                    result_row['mid_price'] = (
                        option['ask'] + option['bid']) / 2

                results.append(result_row)

            except Exception as e:
                logger.warning(
                    f"Error pricing option with strike {option.get('strike', 'N/A')}: {e}")
                continue

        return pd.DataFrame(results)

    def calculate_portfolio_metrics(
        self,
        positions: List[Dict],
        underlying_price: float,
        current_date: Optional[datetime] = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive portfolio metrics.

        Args:
            positions: List of position dictionaries
            underlying_price: Current price of underlying asset
            current_date: Current date (defaults to today)

        Returns:
            Dictionary with portfolio metrics
        """
        if current_date is None:
            current_date = datetime.now()

        # Calculate portfolio Greeks
        portfolio_greeks = self.greeks_calculator.calculate_portfolio_greeks(
            positions, underlying_price, self.risk_free_rate
        )

        # Calculate portfolio value and P&L
        total_value = 0.0
        total_cost = 0.0
        total_theta_decay = 0.0

        for position in positions:
            try:
                quantity = position.get('quantity', 0)
                strike = position.get('strike')
                expiration = position.get('expiration')
                option_type = position.get('option_type', 'call')
                volatility = position.get('volatility', 0.25)
                cost_basis = position.get('cost_basis', 0.0)

                # Price the position
                pricing_result = self.price_option(
                    underlying_price=underlying_price,
                    strike_price=strike,
                    expiration_date=expiration,
                    volatility=volatility,
                    option_type=option_type,
                    current_date=current_date
                )

                position_value = quantity * pricing_result['option_price']
                position_cost = quantity * cost_basis
                position_theta = quantity * pricing_result['theta']

                total_value += position_value
                total_cost += position_cost
                total_theta_decay += position_theta

            except Exception as e:
                logger.warning(f"Error calculating metrics for position: {e}")
                continue

        # Calculate additional metrics
        unrealized_pnl = total_value - total_cost
        pnl_percentage = (unrealized_pnl / total_cost *
                          100) if total_cost != 0 else 0.0

        # Calculate delta hedging requirements
        delta_hedge_ratio = self.greeks_calculator.calculate_delta_hedging_ratio(
            positions, underlying_price, self.risk_free_rate
        )

        # Calculate gamma exposure
        gamma_exposure = self.greeks_calculator.calculate_gamma_exposure(
            positions, underlying_price, 0.01, self.risk_free_rate
        )

        portfolio_metrics = {
            'total_value': total_value,
            'total_cost': total_cost,
            'unrealized_pnl': unrealized_pnl,
            'pnl_percentage': pnl_percentage,
            'daily_theta_decay': total_theta_decay,
            'delta_hedge_ratio': delta_hedge_ratio,
            'gamma_risk': gamma_exposure['total_gamma_risk'],
            **portfolio_greeks
        }

        return portfolio_metrics

    def simulate_price_scenarios(
        self,
        positions: List[Dict],
        current_price: float,
        price_scenarios: List[float],
        current_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Simulate portfolio P&L under different price scenarios.

        Args:
            positions: List of position dictionaries
            current_price: Current underlying price
            price_scenarios: List of price scenarios to test
            current_date: Current date (defaults to today)

        Returns:
            DataFrame with scenario analysis results
        """
        if current_date is None:
            current_date = datetime.now()

        results = []

        # Calculate current portfolio value
        current_metrics = self.calculate_portfolio_metrics(
            positions, current_price, current_date
        )
        current_value = current_metrics['total_value']

        for scenario_price in price_scenarios:
            try:
                # Calculate portfolio metrics at scenario price
                scenario_metrics = self.calculate_portfolio_metrics(
                    positions, scenario_price, current_date
                )

                scenario_value = scenario_metrics['total_value']
                pnl_change = scenario_value - current_value
                price_change_pct = (
                    scenario_price - current_price) / current_price * 100

                result = {
                    'scenario_price': scenario_price,
                    'price_change_pct': price_change_pct,
                    'portfolio_value': scenario_value,
                    'pnl_change': pnl_change,
                    'delta': scenario_metrics['delta'],
                    'gamma': scenario_metrics['gamma'],
                    'theta': scenario_metrics['theta'],
                    'vega': scenario_metrics['vega']
                }

                results.append(result)

            except Exception as e:
                logger.warning(
                    f"Error in scenario analysis for price {scenario_price}: {e}")
                continue

        return pd.DataFrame(results)

    def calculate_break_even_points(
        self,
        positions: List[Dict],
        current_date: Optional[datetime] = None,
        price_range_pct: float = 0.5
    ) -> List[float]:
        """
        Calculate break-even points for the portfolio.

        Args:
            positions: List of position dictionaries
            current_date: Current date (defaults to today)
            price_range_pct: Price range to search (as percentage)

        Returns:
            List of break-even prices
        """
        if not positions:
            return []

        if current_date is None:
            current_date = datetime.now()

        # Find a reasonable price range based on strikes
        strikes = [pos.get('strike', 100)
                   for pos in positions if pos.get('strike')]
        if not strikes:
            return []

        min_strike = min(strikes)
        max_strike = max(strikes)

        # Expand range around strikes
        price_range_start = min_strike * (1 - price_range_pct)
        price_range_end = max_strike * (1 + price_range_pct)

        # Create price array
        price_array = np.linspace(price_range_start, price_range_end, 1000)

        # Calculate portfolio cost
        portfolio_cost = sum(
            pos.get('quantity', 0) * pos.get('cost_basis', 0)
            for pos in positions
        )

        break_even_points = []

        for i, price in enumerate(price_array):
            try:
                # Calculate portfolio value at this price
                portfolio_metrics = self.calculate_portfolio_metrics(
                    positions, price, current_date
                )

                portfolio_value = portfolio_metrics['total_value']
                net_pnl = portfolio_value - portfolio_cost

                # Check if we're near break-even (within small tolerance)
                if abs(net_pnl) < 0.01:  # Within 1 cent
                    break_even_points.append(price)

                # Also check for sign changes between consecutive points
                elif i > 0:
                    prev_metrics = self.calculate_portfolio_metrics(
                        positions, price_array[i-1], current_date
                    )
                    prev_pnl = prev_metrics['total_value'] - portfolio_cost

                    # If sign changed, interpolate the break-even point
                    if (net_pnl > 0 and prev_pnl < 0) or (net_pnl < 0 and prev_pnl > 0):
                        # Linear interpolation to find more precise break-even
                        if net_pnl != prev_pnl:
                            break_even_price = price_array[i-1] + (
                                price - price_array[i-1]) * (-prev_pnl) / (net_pnl - prev_pnl)
                            break_even_points.append(break_even_price)

            except Exception as e:
                logger.warning(
                    f"Error calculating break-even at price {price}: {e}")
                continue

        # Remove duplicates and sort
        break_even_points = sorted(list(set(break_even_points)))

        return break_even_points

