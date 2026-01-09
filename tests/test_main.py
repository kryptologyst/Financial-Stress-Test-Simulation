"""Unit tests for the financial stress test simulation."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.market_data import MarketDataLoader, PortfolioDataLoader
from src.models.stress_test import StressTestModel
from src.models.portfolio_optimizer import PortfolioOptimizer
from src.backtest.portfolio_backtest import PortfolioBacktest
from src.utils.visualization import FinancialVisualizer


class TestMarketDataLoader:
    """Test cases for MarketDataLoader."""

    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        config = OmegaConf.create({
            'source': 'synthetic',
            'synthetic': {
                'n_periods': 100,
                'assets': [
                    {'name': 'SPY', 'expected_return': 0.08, 'volatility': 0.15, 'asset_type': 'equity'},
                    {'name': 'TLT', 'expected_return': 0.03, 'volatility': 0.05, 'asset_type': 'bond'}
                ]
            },
            'preprocessing': {
                'fill_method': 'forward',
                'remove_outliers': False,
                'outlier_threshold': 3.0
            }
        })
        
        loader = MarketDataLoader(config)
        data = loader.load_data()
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0
        assert 'returns' in data.columns
        assert 'log_returns' in data.columns
        assert 'volatility' in data.columns

    def test_data_preprocessing(self):
        """Test data preprocessing functionality."""
        # Create sample data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        symbols = ['SPY', 'TLT']
        
        data = []
        for symbol in symbols:
            for i, date in enumerate(dates):
                data.append({
                    'date': date,
                    'symbol': symbol,
                    'open': 100 + i,
                    'high': 105 + i,
                    'low': 95 + i,
                    'close': 100 + i,
                    'volume': 1000000
                })
        
        df = pd.DataFrame(data)
        df = df.set_index(['date', 'symbol'])
        
        config = OmegaConf.create({
            'preprocessing': {
                'fill_method': 'forward',
                'remove_outliers': False,
                'outlier_threshold': 3.0
            }
        })
        
        loader = MarketDataLoader(config)
        processed_data = loader.preprocess_data(df)
        
        assert 'returns' in processed_data.columns
        assert 'log_returns' in processed_data.columns
        assert 'volatility' in processed_data.columns


class TestStressTestModel:
    """Test cases for StressTestModel."""

    def test_risk_metrics_calculation(self):
        """Test risk metrics calculation."""
        config = OmegaConf.create({
            'risk_metrics': {
                'confidence_levels': [0.95, 0.99],
                'time_horizons': [1, 5, 10]
            },
            'monte_carlo': {
                'n_simulations': 1000
            },
            'stress_scenarios': {}
        })
        
        model = StressTestModel(config)
        
        # Create sample returns
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 1000))
        
        metrics = model.calculate_risk_metrics(returns)
        
        assert 'annual_return' in metrics
        assert 'annual_volatility' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'var_95_historical' in metrics
        assert 'var_99_historical' in metrics

    def test_stress_test_scenarios(self):
        """Test stress test scenario application."""
        config = OmegaConf.create({
            'risk_metrics': {
                'confidence_levels': [0.95],
                'time_horizons': [1]
            },
            'monte_carlo': {
                'n_simulations': 1000
            },
            'stress_scenarios': {
                'market_crash': {
                    'stock_shock': -0.30,
                    'bond_shock': -0.10,
                    'volatility_multiplier': 2.0,
                    'correlation_increase': 0.3
                }
            }
        })
        
        model = StressTestModel(config)
        
        # Create sample data
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 1000))
        weights = pd.Series({'SPY': 0.6, 'TLT': 0.4})
        
        stress_results = model.run_stress_test(returns, weights)
        
        assert 'market_crash' in stress_results
        assert 'scenario_config' in stress_results['market_crash']
        assert 'stressed_metrics' in stress_results['market_crash']
        assert 'baseline_metrics' in stress_results['market_crash']
        assert 'impact' in stress_results['market_crash']


class TestPortfolioOptimizer:
    """Test cases for PortfolioOptimizer."""

    def test_mean_variance_optimization(self):
        """Test mean-variance portfolio optimization."""
        config = OmegaConf.create({
            'method': 'mean_variance',
            'constraints': {
                'max_weight': 0.4,
                'min_weight': 0.05,
                'max_turnover': 0.2
            },
            'risk_free_rate': 0.02,
            'transaction_costs': 0.001
        })
        
        optimizer = PortfolioOptimizer(config)
        
        # Create sample data
        np.random.seed(42)
        n_assets = 5
        expected_returns = pd.Series(np.random.normal(0.08, 0.02, n_assets))
        expected_returns.index = [f'Asset_{i}' for i in range(n_assets)]
        
        # Create covariance matrix
        cov_matrix = pd.DataFrame(
            np.random.randn(n_assets, n_assets),
            index=expected_returns.index,
            columns=expected_returns.index
        )
        cov_matrix = cov_matrix @ cov_matrix.T  # Make positive definite
        
        results = optimizer.optimize_portfolio(expected_returns, cov_matrix)
        
        assert 'weights' in results
        assert 'expected_return' in results
        assert 'volatility' in results
        assert 'sharpe_ratio' in results
        assert abs(results['weights'].sum() - 1.0) < 1e-6

    def test_efficient_frontier(self):
        """Test efficient frontier calculation."""
        config = OmegaConf.create({
            'method': 'mean_variance',
            'constraints': {
                'max_weight': 0.4,
                'min_weight': 0.05,
                'max_turnover': 0.2
            },
            'risk_free_rate': 0.02,
            'transaction_costs': 0.001
        })
        
        optimizer = PortfolioOptimizer(config)
        
        # Create sample data
        np.random.seed(42)
        n_assets = 3
        expected_returns = pd.Series(np.random.normal(0.08, 0.02, n_assets))
        expected_returns.index = [f'Asset_{i}' for i in range(n_assets)]
        
        cov_matrix = pd.DataFrame(
            np.random.randn(n_assets, n_assets),
            index=expected_returns.index,
            columns=expected_returns.index
        )
        cov_matrix = cov_matrix @ cov_matrix.T
        
        frontier = optimizer.calculate_efficient_frontier(expected_returns, cov_matrix, n_portfolios=10)
        
        assert 'weights' in frontier
        assert 'returns' in frontier
        assert 'volatilities' in frontier
        assert len(frontier['returns']) > 0


class TestPortfolioBacktest:
    """Test cases for PortfolioBacktest."""

    def test_backtest_execution(self):
        """Test basic backtest execution."""
        config = OmegaConf.create({
            'initial_capital': 100000,
            'rebalance_frequency': 'monthly',
            'transaction_costs': 0.001,
            'borrowing_costs': 0.02,
            'risk_management': {
                'max_position_weight': 0.4,
                'min_position_weight': 0.05,
                'max_leverage': 1.0,
                'stop_loss': 0.05,
                'take_profit': 0.15
            },
            'benchmark': {
                'symbol': 'SPY',
                'weight': 1.0
            },
            'metrics': ['total_return', 'annualized_return', 'volatility', 'sharpe_ratio'],
            'stress_testing': {
                'enabled': False,
                'scenarios': [],
                'frequency': 'quarterly'
            }
        })
        
        backtest = PortfolioBacktest(config)
        
        # Create sample market data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        symbols = ['SPY', 'TLT']
        
        market_data = []
        for symbol in symbols:
            for i, date in enumerate(dates):
                market_data.append({
                    'date': date,
                    'symbol': symbol,
                    'open': 100 + i * 0.01,
                    'high': 105 + i * 0.01,
                    'low': 95 + i * 0.01,
                    'close': 100 + i * 0.01,
                    'volume': 1000000,
                    'returns': np.random.normal(0.001, 0.02)
                })
        
        market_df = pd.DataFrame(market_data)
        market_df = market_df.set_index(['date', 'symbol'])
        
        # Create portfolio weights
        portfolio_weights = pd.DataFrame({
            date: pd.Series([0.6, 0.4], index=symbols)
            for date in dates[::30]  # Monthly rebalancing
        }).T
        
        results = backtest.run_backtest(market_df, portfolio_weights)
        
        assert 'portfolio_history' in results
        assert 'trade_history' in results
        assert 'performance_metrics' in results
        assert 'final_portfolio_value' in results
        assert 'total_return' in results


class TestFinancialVisualizer:
    """Test cases for FinancialVisualizer."""

    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        config = OmegaConf.create({
            'paths': {
                'assets_dir': 'test_assets'
            }
        })
        
        visualizer = FinancialVisualizer(config)
        assert visualizer.config == config
        assert visualizer.assets_dir.exists()

    def test_portfolio_performance_plot(self):
        """Test portfolio performance plotting."""
        config = OmegaConf.create({
            'paths': {
                'assets_dir': 'test_assets'
            }
        })
        
        visualizer = FinancialVisualizer(config)
        
        # Create sample portfolio history
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        portfolio_history = pd.DataFrame({
            'date': dates,
            'portfolio_value': 100000 * np.cumprod(1 + np.random.normal(0.001, 0.02, 100)),
            'portfolio_return': np.random.normal(0.001, 0.02, 100),
            'transaction_cost': np.random.uniform(0, 0.001, 100),
            'weights': [{'SPY': 0.6, 'TLT': 0.4}] * 100
        })
        portfolio_history = portfolio_history.set_index('date')
        
        # Test that plotting doesn't raise errors
        try:
            visualizer.plot_portfolio_performance(portfolio_history)
            assert True
        except Exception as e:
            pytest.fail(f"Plotting failed with error: {e}")


class TestIntegration:
    """Integration tests."""

    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # This would test the complete workflow from data loading to visualization
        # For now, just test that the modules can be imported and initialized
        
        config = OmegaConf.create({
            'source': 'synthetic',
            'synthetic': {
                'n_periods': 100,
                'assets': [
                    {'name': 'SPY', 'expected_return': 0.08, 'volatility': 0.15, 'asset_type': 'equity'},
                    {'name': 'TLT', 'expected_return': 0.03, 'volatility': 0.05, 'asset_type': 'bond'}
                ]
            },
            'preprocessing': {
                'fill_method': 'forward',
                'remove_outliers': False,
                'outlier_threshold': 3.0
            },
            'risk_metrics': {
                'confidence_levels': [0.95],
                'time_horizons': [1]
            },
            'monte_carlo': {
                'n_simulations': 1000
            },
            'stress_scenarios': {
                'market_crash': {
                    'stock_shock': -0.30,
                    'bond_shock': -0.10,
                    'volatility_multiplier': 2.0,
                    'correlation_increase': 0.3
                }
            },
            'method': 'mean_variance',
            'constraints': {
                'max_weight': 0.4,
                'min_weight': 0.05,
                'max_turnover': 0.2
            },
            'risk_free_rate': 0.02,
            'transaction_costs': 0.001,
            'paths': {
                'assets_dir': 'test_assets'
            }
        })
        
        # Test that all modules can be initialized
        data_loader = MarketDataLoader(config)
        stress_model = StressTestModel(config)
        optimizer = PortfolioOptimizer(config)
        visualizer = FinancialVisualizer(config)
        
        assert data_loader is not None
        assert stress_model is not None
        assert optimizer is not None
        assert visualizer is not None


if __name__ == "__main__":
    pytest.main([__file__])
