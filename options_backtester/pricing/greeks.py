"""
Greeks calculation utilities and portfolio-level Greeks tracking.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
from .black_scholes import BlackScholes
import logging

logger = logging.getLogger(__name__)


class GreeksCalculator:
    """
    Advanced Greeks calculations and portfolio Greeks tracking.
    """

    def __init__(self):
        """Initialize the Greeks calculator."""
        self.portfolio_positions = []

    def calculate_portfolio_greeks(
        self,
        positions: List[Dict],
        current_price: float,
        risk_free_rate: float = 0.05
    ) -> Dict[str, float]:
        """
        Calculate portfolio-level Greeks.

        Args:
            positions: List of position dictionaries containing:
                      {quantity, strike, expiration, option_type, volatility, etc.}
            current_price: Current underlying price
            risk_free_rate: Risk-free rate

        Returns:
            Dictionary with portfolio Greeks
        """
        portfolio_greeks = {
            'delta': 0.0,
            'gamma': 0.0,
            'theta': 0.0,
            'vega': 0.0,
            'rho': 0.0
        }

        for position in positions:
            try:
                # Extract position details
                quantity = position.get('quantity', 0)
                strike = position.get('strike')
                expiration = position.get('expiration')
                option_type = position.get('option_type', 'call')
                volatility = position.get('volatility', 0.2)
                dividend_yield = position.get('dividend_yield', 0.0)

                # Calculate time to expiration
                if isinstance(expiration, str):
                    expiration = pd.to_datetime(expiration)

                current_date = pd.Timestamp.now()
                time_to_expiry = (expiration - current_date).days / 365.25

                if time_to_expiry <= 0:
                    continue

                # Calculate Greeks for this position
                position_greeks = BlackScholes.calculate_all_greeks(
                    S=current_price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                # Add to portfolio Greeks (weighted by quantity)
                for greek, value in position_greeks.items():
                    portfolio_greeks[greek] += quantity * value

            except Exception as e:
                logger.warning(f"Error calculating Greeks for position: {e}")
                continue

        return portfolio_greeks

    def calculate_position_greeks_series(
        self,
        position: Dict,
        price_range: np.ndarray,
        risk_free_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate Greeks across a range of underlying prices.

        Args:
            position: Position dictionary
            price_range: Array of underlying prices
            risk_free_rate: Risk-free rate

        Returns:
            DataFrame with Greeks for each price point
        """
        results = []

        # Extract position details
        strike = position.get('strike')
        expiration = position.get('expiration')
        option_type = position.get('option_type', 'call')
        volatility = position.get('volatility', 0.2)
        dividend_yield = position.get('dividend_yield', 0.0)

        # Calculate time to expiration
        if isinstance(expiration, str):
            expiration = pd.to_datetime(expiration)

        current_date = pd.Timestamp.now()
        time_to_expiry = (expiration - current_date).days / 365.25

        if time_to_expiry <= 0:
            return pd.DataFrame()

        for price in price_range:
            try:
                # Calculate option price
                option_price = BlackScholes.option_price(
                    S=price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                # Calculate Greeks
                greeks = BlackScholes.calculate_all_greeks(
                    S=price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                result = {
                    'underlying_price': price,
                    'option_price': option_price,
                    **greeks
                }

                results.append(result)

            except Exception as e:
                logger.warning(
                    f"Error calculating Greeks for price {price}: {e}")
                continue

        return pd.DataFrame(results)

    def calculate_time_decay_profile(
        self,
        position: Dict,
        current_price: float,
        days_ahead: int = 30,
        risk_free_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate how Greeks change over time (time decay profile).

        Args:
            position: Position dictionary
            current_price: Current underlying price
            days_ahead: Number of days to project forward
            risk_free_rate: Risk-free rate

        Returns:
            DataFrame with Greeks over time
        """
        results = []

        # Extract position details
        strike = position.get('strike')
        expiration = position.get('expiration')
        option_type = position.get('option_type', 'call')
        volatility = position.get('volatility', 0.2)
        dividend_yield = position.get('dividend_yield', 0.0)

        # Calculate initial time to expiration
        if isinstance(expiration, str):
            expiration = pd.to_datetime(expiration)

        current_date = pd.Timestamp.now()
        initial_tte = (expiration - current_date).days / 365.25

        if initial_tte <= 0:
            return pd.DataFrame()

        for days in range(days_ahead + 1):
            time_to_expiry = max(initial_tte - (days / 365.25), 0.001)

            try:
                # Calculate option price
                option_price = BlackScholes.option_price(
                    S=current_price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                # Calculate Greeks
                greeks = BlackScholes.calculate_all_greeks(
                    S=current_price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                result = {
                    'days_ahead': days,
                    'time_to_expiry': time_to_expiry,
                    'option_price': option_price,
                    **greeks
                }

                results.append(result)

            except Exception as e:
                logger.warning(f"Error calculating Greeks for day {days}: {e}")
                continue

        return pd.DataFrame(results)

    def calculate_volatility_sensitivity(
        self,
        position: Dict,
        current_price: float,
        vol_range: np.ndarray,
        risk_free_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate how option price and Greeks change with volatility.

        Args:
            position: Position dictionary
            current_price: Current underlying price
            vol_range: Array of volatility values to test
            risk_free_rate: Risk-free rate

        Returns:
            DataFrame with results for each volatility level
        """
        results = []

        # Extract position details
        strike = position.get('strike')
        expiration = position.get('expiration')
        option_type = position.get('option_type', 'call')
        dividend_yield = position.get('dividend_yield', 0.0)

        # Calculate time to expiration
        if isinstance(expiration, str):
            expiration = pd.to_datetime(expiration)

        current_date = pd.Timestamp.now()
        time_to_expiry = (expiration - current_date).days / 365.25

        if time_to_expiry <= 0:
            return pd.DataFrame()

        for volatility in vol_range:
            try:
                # Calculate option price
                option_price = BlackScholes.option_price(
                    S=current_price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                # Calculate Greeks
                greeks = BlackScholes.calculate_all_greeks(
                    S=current_price,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    sigma=volatility,
                    option_type=option_type,
                    q=dividend_yield
                )

                result = {
                    'volatility': volatility,
                    'option_price': option_price,
                    **greeks
                }

                results.append(result)

            except Exception as e:
                logger.warning(
                    f"Error calculating Greeks for volatility {volatility}: {e}")
                continue

        return pd.DataFrame(results)

    def calculate_delta_hedging_ratio(
        self,
        positions: List[Dict],
        current_price: float,
        risk_free_rate: float = 0.05
    ) -> float:
        """
        Calculate the delta hedging ratio for a portfolio.

        Args:
            positions: List of position dictionaries
            current_price: Current underlying price
            risk_free_rate: Risk-free rate

        Returns:
            Delta hedging ratio (number of shares needed to hedge)
        """
        portfolio_greeks = self.calculate_portfolio_greeks(
            positions, current_price, risk_free_rate
        )

        # Return negative delta to hedge the portfolio
        return -portfolio_greeks['delta']

    def calculate_gamma_exposure(
        self,
        positions: List[Dict],
        current_price: float,
        price_move: float = 0.01,
        risk_free_rate: float = 0.05
    ) -> Dict[str, float]:
        """
        Calculate gamma exposure and potential delta changes.

        Args:
            positions: List of position dictionaries
            current_price: Current underlying price
            price_move: Price move to test (as percentage)
            risk_free_rate: Risk-free rate

        Returns:
            Dictionary with gamma exposure metrics
        """
        # Calculate current delta
        current_greeks = self.calculate_portfolio_greeks(
            positions, current_price, risk_free_rate
        )

        # Calculate delta after price move up
        up_price = current_price * (1 + price_move)
        up_greeks = self.calculate_portfolio_greeks(
            positions, up_price, risk_free_rate
        )

        # Calculate delta after price move down
        down_price = current_price * (1 - price_move)
        down_greeks = self.calculate_portfolio_greeks(
            positions, down_price, risk_free_rate
        )

        # Calculate gamma-related metrics
        delta_change_up = up_greeks['delta'] - current_greeks['delta']
        delta_change_down = current_greeks['delta'] - down_greeks['delta']

        gamma_exposure = {
            'current_delta': current_greeks['delta'],
            'current_gamma': current_greeks['gamma'],
            'delta_change_up': delta_change_up,
            'delta_change_down': delta_change_down,
            'gamma_pnl_up': delta_change_up * current_price * price_move,
            'gamma_pnl_down': delta_change_down * current_price * price_move,
            'total_gamma_risk': abs(delta_change_up) + abs(delta_change_down)
        }

        return gamma_exposure

    def calculate_theta_decay(
        self,
        positions: List[Dict],
        current_price: float,
        days: int = 1,
        risk_free_rate: float = 0.05
    ) -> float:
        """
        Calculate expected theta decay over specified days.

        Args:
            positions: List of position dictionaries
            current_price: Current underlying price
            days: Number of days for theta decay calculation
            risk_free_rate: Risk-free rate

        Returns:
            Expected theta decay in dollars
        """
        portfolio_greeks = self.calculate_portfolio_greeks(
            positions, current_price, risk_free_rate
        )

        # Theta is per day, so multiply by number of days
        theta_decay = portfolio_greeks['theta'] * days

        return theta_decay

    def calculate_vega_exposure(
        self,
        positions: List[Dict],
        current_price: float,
        vol_change: float = 0.01,
        risk_free_rate: float = 0.05
    ) -> float:
        """
        Calculate vega exposure for volatility changes.

        Args:
            positions: List of position dictionaries
            current_price: Current underlying price
            vol_change: Volatility change (e.g., 0.01 for 1% increase)
            risk_free_rate: Risk-free rate

        Returns:
            Expected P&L change from volatility move
        """
        portfolio_greeks = self.calculate_portfolio_greeks(
            positions, current_price, risk_free_rate
        )

        # Vega exposure in dollars per 1% volatility change
        vega_exposure = portfolio_greeks['vega'] * vol_change * 100

        return vega_exposure

