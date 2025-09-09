"""
Black-Scholes option pricing model implementation.
"""

import numpy as np
from scipy.stats import norm
from typing import Union, Dict
import logging

logger = logging.getLogger(__name__)


class BlackScholes:
    """
    Black-Scholes option pricing model.
    """

    @staticmethod
    def calculate_d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate d1 parameter for Black-Scholes formula.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            d1 value
        """
        if T <= 0:
            return float('inf') if S > K else float('-inf')

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return d1

    @staticmethod
    def calculate_d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate d2 parameter for Black-Scholes formula.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            d2 value
        """
        if T <= 0:
            return float('inf') if S > K else float('-inf')

        d1 = BlackScholes.calculate_d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        return d2

    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
        """
        Calculate European call option price using Black-Scholes formula.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield (default 0.0)

        Returns:
            Call option price
        """
        if T <= 0:
            return max(S - K, 0)

        if sigma <= 0:
            return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)

        try:
            # Adjust stock price for dividends
            S_adj = S * np.exp(-q * T)

            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)
            d2 = d1 - sigma * np.sqrt(T)

            call_price = (S_adj * norm.cdf(d1) -
                          K * np.exp(-r * T) * norm.cdf(d2))

            return max(call_price, 0)

        except Exception as e:
            logger.warning(f"Error calculating call price: {e}")
            return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)

    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
        """
        Calculate European put option price using Black-Scholes formula.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield (default 0.0)

        Returns:
            Put option price
        """
        if T <= 0:
            return max(K - S, 0)

        if sigma <= 0:
            return max(K * np.exp(-r * T) - S * np.exp(-q * T), 0)

        try:
            # Adjust stock price for dividends
            S_adj = S * np.exp(-q * T)

            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)
            d2 = d1 - sigma * np.sqrt(T)

            put_price = (K * np.exp(-r * T) * norm.cdf(-d2) -
                         S_adj * norm.cdf(-d1))

            return max(put_price, 0)

        except Exception as e:
            logger.warning(f"Error calculating put price: {e}")
            return max(K * np.exp(-r * T) - S * np.exp(-q * T), 0)

    @staticmethod
    def option_price(
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str,
        q: float = 0.0
    ) -> float:
        """
        Calculate option price for given type.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)

        Returns:
            Option price
        """
        if option_type.lower() == 'call':
            return BlackScholes.call_price(S, K, T, r, sigma, q)
        elif option_type.lower() == 'put':
            return BlackScholes.put_price(S, K, T, r, sigma, q)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

    @staticmethod
    def implied_volatility(
        market_price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str,
        q: float = 0.0,
        max_iterations: int = 100,
        tolerance: float = 1e-6
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.

        Args:
            market_price: Observed market price
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance

        Returns:
            Implied volatility
        """
        if T <= 0 or market_price <= 0:
            return 0.0

        # Initial guess
        sigma = 0.3

        for i in range(max_iterations):
            try:
                # Calculate option price and vega
                price = BlackScholes.option_price(
                    S, K, T, r, sigma, option_type, q)
                vega = BlackScholes.vega(S, K, T, r, sigma, q)

                # Check for convergence
                price_diff = price - market_price

                if abs(price_diff) < tolerance:
                    return sigma

                # Newton-Raphson update
                if vega != 0:
                    sigma = sigma - price_diff / vega
                else:
                    break

                # Ensure sigma stays positive
                sigma = max(sigma, 0.001)

            except Exception as e:
                logger.warning(f"Error in implied volatility calculation: {e}")
                break

        # If convergence failed, return a reasonable estimate
        return max(sigma, 0.001)

    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str, q: float = 0.0) -> float:
        """
        Calculate option delta.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)

        Returns:
            Option delta
        """
        if T <= 0:
            if option_type.lower() == 'call':
                return 1.0 if S > K else 0.0
            else:
                return -1.0 if S < K else 0.0

        if sigma <= 0:
            return 0.0

        try:
            S_adj = S * np.exp(-q * T)
            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)

            if option_type.lower() == 'call':
                return np.exp(-q * T) * norm.cdf(d1)
            else:
                return -np.exp(-q * T) * norm.cdf(-d1)

        except Exception as e:
            logger.warning(f"Error calculating delta: {e}")
            return 0.0

    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
        """
        Calculate option gamma.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield (default 0.0)

        Returns:
            Option gamma
        """
        if T <= 0 or sigma <= 0:
            return 0.0

        try:
            S_adj = S * np.exp(-q * T)
            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)

            gamma = (np.exp(-q * T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))
            return gamma

        except Exception as e:
            logger.warning(f"Error calculating gamma: {e}")
            return 0.0

    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str, q: float = 0.0) -> float:
        """
        Calculate option theta (time decay).

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)

        Returns:
            Option theta (per day)
        """
        if T <= 0:
            return 0.0

        if sigma <= 0:
            return 0.0

        try:
            S_adj = S * np.exp(-q * T)
            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)
            d2 = d1 - sigma * np.sqrt(T)

            if option_type.lower() == 'call':
                theta = ((-S_adj * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) -
                         r * K * np.exp(-r * T) * norm.cdf(d2) +
                         q * S_adj * norm.cdf(d1))
            else:
                theta = ((-S_adj * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) +
                         r * K * np.exp(-r * T) * norm.cdf(-d2) -
                         q * S_adj * norm.cdf(-d1))

            # Convert from per year to per day
            return theta / 365.25

        except Exception as e:
            logger.warning(f"Error calculating theta: {e}")
            return 0.0

    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
        """
        Calculate option vega.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield (default 0.0)

        Returns:
            Option vega
        """
        if T <= 0 or sigma <= 0:
            return 0.0

        try:
            S_adj = S * np.exp(-q * T)
            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)

            vega = S_adj * norm.pdf(d1) * np.sqrt(T)

            # Convert to percentage points
            return vega / 100

        except Exception as e:
            logger.warning(f"Error calculating vega: {e}")
            return 0.0

    @staticmethod
    def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str, q: float = 0.0) -> float:
        """
        Calculate option rho.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)

        Returns:
            Option rho
        """
        if T <= 0 or sigma <= 0:
            return 0.0

        try:
            S_adj = S * np.exp(-q * T)
            d1 = BlackScholes.calculate_d1(S_adj, K, T, r, sigma)
            d2 = d1 - sigma * np.sqrt(T)

            if option_type.lower() == 'call':
                rho = K * T * np.exp(-r * T) * norm.cdf(d2)
            else:
                rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)

            # Convert to percentage points
            return rho / 100

        except Exception as e:
            logger.warning(f"Error calculating rho: {e}")
            return 0.0

    @staticmethod
    def calculate_all_greeks(
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str,
        q: float = 0.0
    ) -> Dict[str, float]:
        """
        Calculate all Greeks for an option.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            q: Dividend yield (default 0.0)

        Returns:
            Dictionary containing all Greeks
        """
        greeks = {
            'delta': BlackScholes.delta(S, K, T, r, sigma, option_type, q),
            'gamma': BlackScholes.gamma(S, K, T, r, sigma, q),
            'theta': BlackScholes.theta(S, K, T, r, sigma, option_type, q),
            'vega': BlackScholes.vega(S, K, T, r, sigma, q),
            'rho': BlackScholes.rho(S, K, T, r, sigma, option_type, q)
        }

        return greeks

