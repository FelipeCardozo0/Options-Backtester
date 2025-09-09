"""
Basic functionality tests for the Options Backtesting Framework.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from options_backtester.pricing.black_scholes import BlackScholes
from options_backtester.pricing.options_calculator import OptionsCalculator
from options_backtester.risk.risk_metrics import RiskMetrics
from options_backtester.strategies.covered_call import CoveredCall


class TestBasicFunctionality(unittest.TestCase):
    """Test basic functionality of core components."""

    def setUp(self):
        """Set up test fixtures."""
        self.stock_price = 100.0
        self.strike_price = 105.0
        self.time_to_expiry = 0.25  # 3 months
        self.risk_free_rate = 0.05
        self.volatility = 0.25

        # Sample returns data
        np.random.seed(42)
        self.sample_returns = pd.Series(np.random.normal(0.001, 0.02, 252))

    def test_black_scholes_call_pricing(self):
        """Test Black-Scholes call option pricing."""
        call_price = BlackScholes.call_price(
            S=self.stock_price,
            K=self.strike_price,
            T=self.time_to_expiry,
            r=self.risk_free_rate,
            sigma=self.volatility
        )

        # Call price should be positive and reasonable
        self.assertGreater(call_price, 0)
        # Should be less than stock price
        self.assertLess(call_price, self.stock_price)

    def test_black_scholes_put_pricing(self):
        """Test Black-Scholes put option pricing."""
        put_price = BlackScholes.put_price(
            S=self.stock_price,
            K=self.strike_price,
            T=self.time_to_expiry,
            r=self.risk_free_rate,
            sigma=self.volatility
        )

        # Put price should be positive and reasonable
        self.assertGreater(put_price, 0)
        # Should be less than strike price
        self.assertLess(put_price, self.strike_price)

    def test_put_call_parity(self):
        """Test put-call parity relationship."""
        call_price = BlackScholes.call_price(
            S=self.stock_price,
            K=self.strike_price,
            T=self.time_to_expiry,
            r=self.risk_free_rate,
            sigma=self.volatility
        )

        put_price = BlackScholes.put_price(
            S=self.stock_price,
            K=self.strike_price,
            T=self.time_to_expiry,
            r=self.risk_free_rate,
            sigma=self.volatility
        )

        # Put-call parity: C - P = S - K * e^(-r*T)
        parity_left = call_price - put_price
        parity_right = self.stock_price - self.strike_price * \
            np.exp(-self.risk_free_rate * self.time_to_expiry)

        self.assertAlmostEqual(parity_left, parity_right, places=4)

    def test_greeks_calculation(self):
        """Test Greeks calculations."""
        greeks = BlackScholes.calculate_all_greeks(
            S=self.stock_price,
            K=self.strike_price,
            T=self.time_to_expiry,
            r=self.risk_free_rate,
            sigma=self.volatility,
            option_type='call'
        )

        # Check that all Greeks are present and reasonable
        self.assertIn('delta', greeks)
        self.assertIn('gamma', greeks)
        self.assertIn('theta', greeks)
        self.assertIn('vega', greeks)
        self.assertIn('rho', greeks)

        # Delta should be between 0 and 1 for calls
        self.assertGreaterEqual(greeks['delta'], 0)
        self.assertLessEqual(greeks['delta'], 1)

        # Gamma should be positive
        self.assertGreaterEqual(greeks['gamma'], 0)

        # Theta should be negative for long options (time decay)
        self.assertLessEqual(greeks['theta'], 0)

        # Vega should be positive
        self.assertGreaterEqual(greeks['vega'], 0)

    def test_options_calculator(self):
        """Test the main options calculator interface."""
        calc = OptionsCalculator(risk_free_rate=self.risk_free_rate)

        result = calc.price_option(
            underlying_price=self.stock_price,
            strike_price=self.strike_price,
            expiration_date=datetime.now() + timedelta(days=90),
            volatility=self.volatility,
            option_type='call'
        )

        # Check that result contains expected keys
        expected_keys = ['option_price', 'delta', 'gamma', 'theta', 'vega', 'rho',
                         'intrinsic_value', 'time_value', 'time_to_expiry']

        for key in expected_keys:
            self.assertIn(key, result)

        # Check that values are reasonable
        self.assertGreater(result['option_price'], 0)
        self.assertEqual(result['intrinsic_value'], 0)  # OTM call
        self.assertGreater(result['time_value'], 0)

    def test_risk_metrics_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        risk_calc = RiskMetrics()

        sharpe = risk_calc.calculate_sharpe_ratio(
            returns=self.sample_returns,
            risk_free_rate=self.risk_free_rate
        )

        # Sharpe ratio should be a finite number
        self.assertIsInstance(sharpe, float)
        self.assertTrue(np.isfinite(sharpe))

    def test_risk_metrics_max_drawdown(self):
        """Test maximum drawdown calculation."""
        risk_calc = RiskMetrics()

        max_dd = risk_calc.calculate_max_drawdown(self.sample_returns)

        # Max drawdown should be non-negative
        self.assertGreaterEqual(max_dd, 0)
        self.assertLessEqual(max_dd, 1)  # Should not exceed 100%

    def test_risk_metrics_var(self):
        """Test Value at Risk calculation."""
        risk_calc = RiskMetrics()

        var_95 = risk_calc.calculate_value_at_risk(
            returns=self.sample_returns,
            confidence_level=0.95
        )

        var_99 = risk_calc.calculate_value_at_risk(
            returns=self.sample_returns,
            confidence_level=0.99
        )

        # VaR should be positive (representing potential loss)
        self.assertGreater(var_95, 0)
        self.assertGreater(var_99, 0)

        # 99% VaR should be higher than 95% VaR
        self.assertGreater(var_99, var_95)

    def test_covered_call_initialization(self):
        """Test Covered Call strategy initialization."""
        strategy = CoveredCall(
            symbol="TEST",
            initial_capital=100000,
            strike_selection='otm',
            otm_percentage=0.05
        )

        # Check basic properties
        self.assertEqual(strategy.name, "Covered Call")
        self.assertEqual(strategy.symbol, "TEST")
        self.assertEqual(strategy.initial_capital, 100000)
        self.assertEqual(strategy.current_capital, 100000)

        # Check parameters
        params = strategy.get_parameters()
        self.assertIn('strike_selection', params)
        self.assertIn('otm_percentage', params)
        self.assertEqual(params['strike_selection'], 'otm')
        self.assertEqual(params['otm_percentage'], 0.05)

    def test_comprehensive_risk_metrics(self):
        """Test comprehensive risk metrics calculation."""
        risk_calc = RiskMetrics()

        metrics = risk_calc.calculate_comprehensive_metrics(
            returns=self.sample_returns,
            risk_free_rate=self.risk_free_rate
        )

        # Check that all expected metrics are present
        expected_metrics = [
            'total_return', 'annualized_return', 'volatility',
            'sharpe_ratio', 'sortino_ratio', 'calmar_ratio',
            'max_drawdown', 'win_rate', 'profit_factor',
            'var_95', 'var_99', 'skewness', 'kurtosis'
        ]

        for metric in expected_metrics:
            self.assertIn(metric, metrics)
            self.assertTrue(np.isfinite(metrics[metric]))


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""

    def test_zero_volatility(self):
        """Test pricing with zero volatility."""
        # With zero volatility, option price should equal intrinsic value
        stock_price = 100
        strike_price = 95  # ITM call

        call_price = BlackScholes.call_price(
            S=stock_price,
            K=strike_price,
            T=0.25,
            r=0.05,
            sigma=0.0  # Zero volatility
        )

        expected_intrinsic = max(stock_price - strike_price, 0)
        self.assertAlmostEqual(call_price, expected_intrinsic, places=2)

    def test_zero_time_to_expiry(self):
        """Test pricing at expiration."""
        stock_price = 100
        strike_price = 95

        call_price = BlackScholes.call_price(
            S=stock_price,
            K=strike_price,
            T=0.0,  # At expiration
            r=0.05,
            sigma=0.25
        )

        expected_intrinsic = max(stock_price - strike_price, 0)
        self.assertAlmostEqual(call_price, expected_intrinsic, places=2)

    def test_empty_returns_series(self):
        """Test risk metrics with empty returns."""
        risk_calc = RiskMetrics()
        empty_returns = pd.Series([])

        sharpe = risk_calc.calculate_sharpe_ratio(empty_returns)
        max_dd = risk_calc.calculate_max_drawdown(empty_returns)

        self.assertEqual(sharpe, 0.0)
        self.assertEqual(max_dd, 0.0)

    def test_single_return_value(self):
        """Test risk metrics with single return value."""
        risk_calc = RiskMetrics()
        single_return = pd.Series([0.01])

        # Should handle gracefully without errors
        sharpe = risk_calc.calculate_sharpe_ratio(single_return)
        self.assertTrue(np.isfinite(sharpe))


if __name__ == '__main__':
    unittest.main()

