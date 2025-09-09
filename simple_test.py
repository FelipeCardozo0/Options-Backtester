#!/usr/bin/env python3
"""
Simple test to verify core functionality without external dependencies.
"""

import sys
import os
import numpy as np
from datetime import datetime, timedelta

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_black_scholes_pricing():
    """Test Black-Scholes option pricing."""
    print("🧪 Testing Black-Scholes pricing...")

    try:
        from options_backtester.pricing.black_scholes import BlackScholes

        # Test parameters
        S = 100.0  # Stock price
        K = 105.0  # Strike price
        T = 0.25   # Time to expiry (3 months)
        r = 0.05   # Risk-free rate
        sigma = 0.25  # Volatility

        # Test call pricing
        call_price = BlackScholes.call_price(S, K, T, r, sigma)
        print(f"  Call price: ${call_price:.2f}")

        # Test put pricing
        put_price = BlackScholes.put_price(S, K, T, r, sigma)
        print(f"  Put price: ${put_price:.2f}")

        # Test Greeks
        greeks = BlackScholes.calculate_all_greeks(S, K, T, r, sigma, 'call')
        print(f"  Delta: {greeks['delta']:.3f}")
        print(f"  Gamma: {greeks['gamma']:.4f}")
        print(f"  Theta: ${greeks['theta']:.2f}/day")
        print(f"  Vega: ${greeks['vega']:.2f}")

        # Basic validation
        assert call_price > 0, "Call price should be positive"
        assert put_price > 0, "Put price should be positive"
        assert 0 <= greeks['delta'] <= 1, "Delta should be between 0 and 1"
        assert greeks['gamma'] >= 0, "Gamma should be non-negative"
        assert greeks['theta'] <= 0, "Theta should be negative (time decay)"
        assert greeks['vega'] >= 0, "Vega should be non-negative"

        print("  ✅ Black-Scholes pricing tests passed!")
        return True

    except Exception as e:
        print(f"  ❌ Black-Scholes pricing test failed: {e}")
        return False


def test_options_calculator():
    """Test the options calculator."""
    print("\n🧪 Testing Options Calculator...")

    try:
        from options_backtester.pricing.options_calculator import OptionsCalculator

        calc = OptionsCalculator(risk_free_rate=0.05)

        result = calc.price_option(
            underlying_price=100.0,
            strike_price=105.0,
            expiration_date=datetime.now() + timedelta(days=90),
            volatility=0.25,
            option_type='call'
        )

        print(f"  Option price: ${result['option_price']:.2f}")
        print(f"  Intrinsic value: ${result['intrinsic_value']:.2f}")
        print(f"  Time value: ${result['time_value']:.2f}")

        # Basic validation
        assert result['option_price'] > 0, "Option price should be positive"
        assert result['time_value'] >= 0, "Time value should be non-negative"

        print("  ✅ Options Calculator tests passed!")
        return True

    except Exception as e:
        print(f"  ❌ Options Calculator test failed: {e}")
        return False


def test_strategy_initialization():
    """Test strategy initialization."""
    print("\n🧪 Testing Strategy Initialization...")

    try:
        from options_backtester.strategies.covered_call import CoveredCall

        strategy = CoveredCall(
            symbol="TEST",
            initial_capital=100000,
            strike_selection='otm',
            otm_percentage=0.05
        )

        print(f"  Strategy name: {strategy.name}")
        print(f"  Symbol: {strategy.symbol}")
        print(f"  Initial capital: ${strategy.initial_capital:,}")

        params = strategy.get_parameters()
        print(f"  Parameters: {len(params)} configured")

        # Basic validation
        assert strategy.name == "Covered Call", "Strategy name should be correct"
        assert strategy.symbol == "TEST", "Symbol should be correct"
        assert strategy.initial_capital == 100000, "Initial capital should be correct"

        print("  ✅ Strategy initialization tests passed!")
        return True

    except Exception as e:
        print(f"  ❌ Strategy initialization test failed: {e}")
        return False


def test_risk_metrics():
    """Test basic risk metrics."""
    print("\n🧪 Testing Risk Metrics...")

    try:
        from options_backtester.risk.risk_metrics import RiskMetrics
        import pandas as pd

        # Create sample returns
        np.random.seed(42)
        sample_returns = pd.Series(np.random.normal(0.001, 0.02, 252))

        risk_calc = RiskMetrics()

        # Test Sharpe ratio
        sharpe = risk_calc.calculate_sharpe_ratio(sample_returns)
        print(f"  Sharpe ratio: {sharpe:.2f}")

        # Test max drawdown
        max_dd = risk_calc.calculate_max_drawdown(sample_returns)
        print(f"  Max drawdown: {max_dd:.2%}")

        # Test VaR
        var_95 = risk_calc.calculate_value_at_risk(sample_returns, 0.95)
        print(f"  VaR (95%): {var_95:.2%}")

        # Basic validation
        assert isinstance(sharpe, float), "Sharpe ratio should be a float"
        assert max_dd >= 0, "Max drawdown should be non-negative"
        assert var_95 > 0, "VaR should be positive"

        print("  ✅ Risk metrics tests passed!")
        return True

    except Exception as e:
        print(f"  ❌ Risk metrics test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 Running Simple Functionality Tests")
    print("=" * 50)

    tests = [
        test_black_scholes_pricing,
        test_options_calculator,
        test_strategy_initialization,
        test_risk_metrics
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print(f"\n📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! The core framework is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the error messages above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

