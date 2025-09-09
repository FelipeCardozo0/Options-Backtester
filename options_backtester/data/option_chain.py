"""
Option chain data structure and utilities.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class OptionChain:
    """
    Represents an options chain for a specific expiration date.
    """

    def __init__(self, options_df: pd.DataFrame, underlying_price: float):
        """
        Initialize option chain.

        Args:
            options_df: DataFrame containing options data
            underlying_price: Current price of underlying asset
        """
        self.data = options_df.copy()
        self.underlying_price = underlying_price
        self.expiration = options_df['expiration'].iloc[0] if not options_df.empty else None

        # Separate calls and puts
        self.calls = self.data[self.data['type'] == 'call'].copy()
        self.puts = self.data[self.data['type'] == 'put'].copy()

    def get_atm_strike(self, option_type: str = 'both') -> float:
        """
        Find the at-the-money strike price.

        Args:
            option_type: 'call', 'put', or 'both'

        Returns:
            ATM strike price
        """
        if option_type == 'call':
            strikes = self.calls['strike'].values
        elif option_type == 'put':
            strikes = self.puts['strike'].values
        else:
            strikes = self.data['strike'].values

        if len(strikes) == 0:
            return self.underlying_price

        # Find strike closest to underlying price
        atm_strike = strikes[np.argmin(
            np.abs(strikes - self.underlying_price))]
        return atm_strike

    def get_otm_strikes(self, percentage: float = 0.05, option_type: str = 'both') -> List[float]:
        """
        Get out-of-the-money strike prices.

        Args:
            percentage: How far OTM (e.g., 0.05 for 5%)
            option_type: 'call', 'put', or 'both'

        Returns:
            List of OTM strike prices
        """
        otm_strikes = []

        if option_type in ['call', 'both']:
            # For calls, OTM means strike > underlying
            otm_call_level = self.underlying_price * (1 + percentage)
            call_strikes = self.calls[self.calls['strike']
                                      >= otm_call_level]['strike'].values
            otm_strikes.extend(call_strikes)

        if option_type in ['put', 'both']:
            # For puts, OTM means strike < underlying
            otm_put_level = self.underlying_price * (1 - percentage)
            put_strikes = self.puts[self.puts['strike']
                                    <= otm_put_level]['strike'].values
            otm_strikes.extend(put_strikes)

        return sorted(otm_strikes)

    def get_itm_strikes(self, option_type: str = 'both') -> List[float]:
        """
        Get in-the-money strike prices.

        Args:
            option_type: 'call', 'put', or 'both'

        Returns:
            List of ITM strike prices
        """
        itm_strikes = []

        if option_type in ['call', 'both']:
            # For calls, ITM means strike < underlying
            call_strikes = self.calls[self.calls['strike']
                                      < self.underlying_price]['strike'].values
            itm_strikes.extend(call_strikes)

        if option_type in ['put', 'both']:
            # For puts, ITM means strike > underlying
            put_strikes = self.puts[self.puts['strike']
                                    > self.underlying_price]['strike'].values
            itm_strikes.extend(put_strikes)

        return sorted(itm_strikes)

    def get_option_by_strike(self, strike: float, option_type: str) -> Optional[pd.Series]:
        """
        Get specific option by strike and type.

        Args:
            strike: Strike price
            option_type: 'call' or 'put'

        Returns:
            Option data as Series or None if not found
        """
        if option_type == 'call':
            options = self.calls
        else:
            options = self.puts

        matching = options[options['strike'] == strike]

        if matching.empty:
            return None

        return matching.iloc[0]

    def get_options_by_delta_range(
        self,
        min_delta: float,
        max_delta: float,
        option_type: str = 'both'
    ) -> pd.DataFrame:
        """
        Filter options by delta range.

        Args:
            min_delta: Minimum delta value
            max_delta: Maximum delta value
            option_type: 'call', 'put', or 'both'

        Returns:
            Filtered options DataFrame
        """
        if 'delta' not in self.data.columns:
            logger.warning("Delta not available in options data")
            return pd.DataFrame()

        filtered = self.data.copy()

        if option_type == 'call':
            filtered = self.calls.copy()
        elif option_type == 'put':
            filtered = self.puts.copy()

        # Filter by delta range
        filtered = filtered[
            (filtered['delta'] >= min_delta) &
            (filtered['delta'] <= max_delta)
        ]

        return filtered

    def calculate_implied_volatility_smile(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate the implied volatility smile.

        Returns:
            Tuple of (strikes, call_ivs, put_ivs)
        """
        if 'impliedVolatility' not in self.data.columns:
            logger.warning("Implied volatility not available")
            return np.array([]), np.array([]), np.array([])

        # Get common strikes for both calls and puts
        call_strikes = set(self.calls['strike'].values)
        put_strikes = set(self.puts['strike'].values)
        common_strikes = sorted(call_strikes.intersection(put_strikes))

        if not common_strikes:
            return np.array([]), np.array([]), np.array([])

        call_ivs = []
        put_ivs = []

        for strike in common_strikes:
            call_option = self.get_option_by_strike(strike, 'call')
            put_option = self.get_option_by_strike(strike, 'put')

            if call_option is not None:
                call_ivs.append(call_option['impliedVolatility'])
            else:
                call_ivs.append(np.nan)

            if put_option is not None:
                put_ivs.append(put_option['impliedVolatility'])
            else:
                put_ivs.append(np.nan)

        return np.array(common_strikes), np.array(call_ivs), np.array(put_ivs)

    def get_most_liquid_options(self, n: int = 5, option_type: str = 'both') -> pd.DataFrame:
        """
        Get the most liquid options based on volume and open interest.

        Args:
            n: Number of options to return
            option_type: 'call', 'put', or 'both'

        Returns:
            DataFrame with most liquid options
        """
        if option_type == 'call':
            options = self.calls.copy()
        elif option_type == 'put':
            options = self.puts.copy()
        else:
            options = self.data.copy()

        if options.empty:
            return pd.DataFrame()

        # Create liquidity score (combination of volume and open interest)
        options['liquidity_score'] = (
            options['volume'].fillna(0) * 0.6 +
            options['openInterest'].fillna(0) * 0.4
        )

        # Sort by liquidity score and return top n
        most_liquid = options.nlargest(n, 'liquidity_score')

        return most_liquid.drop('liquidity_score', axis=1)

    def get_moneyness_categories(self) -> Dict[str, pd.DataFrame]:
        """
        Categorize options by moneyness.

        Returns:
            Dictionary with categories: 'deep_itm', 'itm', 'atm', 'otm', 'deep_otm'
        """
        categories = {
            'deep_itm': pd.DataFrame(),
            'itm': pd.DataFrame(),
            'atm': pd.DataFrame(),
            'otm': pd.DataFrame(),
            'deep_otm': pd.DataFrame()
        }

        for _, option in self.data.iterrows():
            strike = option['strike']
            option_type = option['type']

            # Calculate moneyness
            if option_type == 'call':
                moneyness = strike / self.underlying_price
            else:  # put
                moneyness = self.underlying_price / strike

            # Categorize
            if moneyness <= 0.9:
                category = 'deep_itm'
            elif moneyness <= 0.98:
                category = 'itm'
            elif moneyness <= 1.02:
                category = 'atm'
            elif moneyness <= 1.1:
                category = 'otm'
            else:
                category = 'deep_otm'

            if categories[category].empty:
                categories[category] = pd.DataFrame([option])
            else:
                categories[category] = pd.concat(
                    [categories[category], pd.DataFrame([option])], ignore_index=True)

        return categories

    def get_summary_stats(self) -> Dict[str, any]:
        """
        Get summary statistics for the option chain.

        Returns:
            Dictionary with summary statistics
        """
        stats = {
            'expiration': self.expiration,
            'underlying_price': self.underlying_price,
            'total_options': len(self.data),
            'calls_count': len(self.calls),
            'puts_count': len(self.puts),
            'strike_range': (self.data['strike'].min(), self.data['strike'].max()),
            'atm_strike': self.get_atm_strike(),
            'total_volume': self.data['volume'].sum(),
            'total_open_interest': self.data['openInterest'].sum(),
            'avg_implied_vol': self.data['impliedVolatility'].mean() if 'impliedVolatility' in self.data.columns else None
        }

        return stats

