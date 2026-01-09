"""Main application script for Financial Stress Test Simulation."""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.market_data import load_market_data, load_portfolio_data
from models.stress_test import StressTestModel
from models.portfolio_optimizer import PortfolioOptimizer
from backtest.portfolio_backtest import PortfolioBacktest
from utils.visualization import FinancialVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main application function.
    
    Args:
        config: Hydra configuration object.
    """
    logger.info("Starting Financial Stress Test Simulation")
    
    # Set random seed for reproducibility
    np.random.seed(config.seed)
    
    try:
        # Load market data
        logger.info("Loading market data")
        market_data = load_market_data(config.data)
        
        # Load portfolio data
        logger.info("Loading portfolio data")
        portfolio_data = load_portfolio_data(config.data)
        
        # Initialize models
        logger.info("Initializing models")
        stress_model = StressTestModel(config.model)
        optimizer = PortfolioOptimizer(config.optimization)
        backtest = PortfolioBacktest(config.backtest)
        visualizer = FinancialVisualizer(config)
        
        # Calculate portfolio returns
        logger.info("Calculating portfolio returns")
        portfolio_returns = market_data.groupby('date')['returns'].apply(
            lambda x: (x * portfolio_data['weight']).sum()
        )
        
        # Calculate risk metrics
        logger.info("Calculating risk metrics")
        risk_metrics = stress_model.calculate_risk_metrics(portfolio_returns)
        
        # Run stress tests
        logger.info("Running stress tests")
        stress_results = stress_model.run_stress_test(
            portfolio_returns, 
            portfolio_data['weight']
        )
        
        # Run portfolio optimization
        logger.info("Running portfolio optimization")
        expected_returns = market_data.groupby('symbol')['returns'].mean()
        cov_matrix = market_data.groupby('symbol')['returns'].apply(
            lambda x: market_data.groupby('symbol')['returns'].cov().loc[x.name]
        ).unstack()
        
        optimization_results = optimizer.optimize_portfolio(
            expected_returns, 
            cov_matrix
        )
        
        # Run backtest
        logger.info("Running portfolio backtest")
        portfolio_weights_df = pd.DataFrame({
            date: portfolio_data['weight'] 
            for date in market_data.index.get_level_values('date').unique()
        }).T
        
        backtest_results = backtest.run_backtest(
            market_data, 
            portfolio_weights_df
        )
        
        # Generate visualizations
        logger.info("Generating visualizations")
        
        # Portfolio performance
        visualizer.plot_portfolio_performance(
            backtest_results['portfolio_history'],
            save_path=config.paths.assets_dir + "/portfolio_performance.png"
        )
        
        # Drawdown analysis
        visualizer.plot_drawdown_analysis(
            backtest_results['portfolio_history'],
            save_path=config.paths.assets_dir + "/drawdown_analysis.png"
        )
        
        # Risk metrics
        visualizer.plot_risk_metrics(
            risk_metrics,
            save_path=config.paths.assets_dir + "/risk_metrics.png"
        )
        
        # Stress test results
        visualizer.plot_stress_test_results(
            stress_results,
            save_path=config.paths.assets_dir + "/stress_test_results.png"
        )
        
        # Efficient frontier
        efficient_frontier = optimizer.calculate_efficient_frontier(
            expected_returns, 
            cov_matrix
        )
        visualizer.plot_efficient_frontier(
            efficient_frontier,
            optimization_results,
            save_path=config.paths.assets_dir + "/efficient_frontier.png"
        )
        
        # Performance dashboard
        visualizer.create_performance_dashboard(
            backtest_results,
            save_path=config.paths.assets_dir + "/performance_dashboard.png"
        )
        
        # Print results summary
        print_results_summary(risk_metrics, stress_results, optimization_results, backtest_results)
        
        logger.info("Financial Stress Test Simulation completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main application: {e}")
        raise


def print_results_summary(risk_metrics: Dict[str, float], 
                         stress_results: Dict[str, Any],
                         optimization_results: Dict[str, Any],
                         backtest_results: Dict[str, Any]) -> None:
    """Print a summary of the results.
    
    Args:
        risk_metrics: Risk metrics dictionary.
        stress_results: Stress test results.
        optimization_results: Portfolio optimization results.
        backtest_results: Backtest results.
    """
    print("\n" + "="*80)
    print("FINANCIAL STRESS TEST SIMULATION - RESULTS SUMMARY")
    print("="*80)
    
    # Portfolio performance
    print("\n📈 PORTFOLIO PERFORMANCE:")
    print(f"  Total Return: {backtest_results['total_return']:.2%}")
    print(f"  Annualized Return: {risk_metrics.get('annual_return', 0):.2%}")
    print(f"  Annualized Volatility: {risk_metrics.get('annual_volatility', 0):.2%}")
    print(f"  Sharpe Ratio: {risk_metrics.get('sharpe_ratio', 0):.2f}")
    print(f"  Sortino Ratio: {risk_metrics.get('sortino_ratio', 0):.2f}")
    print(f"  Calmar Ratio: {risk_metrics.get('calmar_ratio', 0):.2f}")
    
    # Risk metrics
    print("\n🎯 RISK METRICS:")
    print(f"  Maximum Drawdown: {risk_metrics.get('max_drawdown', 0):.2%}")
    print(f"  VaR 95%: {risk_metrics.get('var_95_historical', 0):.2%}")
    print(f"  VaR 99%: {risk_metrics.get('var_99_historical', 0):.2%}")
    print(f"  Expected Shortfall 95%: {risk_metrics.get('es_95', 0):.2%}")
    print(f"  Expected Shortfall 99%: {risk_metrics.get('es_99', 0):.2%}")
    
    # Optimization results
    print("\n⚖️ PORTFOLIO OPTIMIZATION:")
    print(f"  Optimization Method: {optimization_results.get('method', 'N/A')}")
    print(f"  Expected Return: {optimization_results.get('expected_return', 0):.2%}")
    print(f"  Expected Volatility: {optimization_results.get('volatility', 0):.2%}")
    print(f"  Optimal Sharpe Ratio: {optimization_results.get('sharpe_ratio', 0):.2f}")
    
    # Stress test results
    print("\n⚡ STRESS TEST RESULTS:")
    for scenario_name, results in stress_results.items():
        print(f"\n  {scenario_name.replace('_', ' ').title()}:")
        
        # Return impact
        baseline_return = results['baseline_metrics']['annual_return']
        stressed_return = results['stressed_metrics']['annual_return']
        return_change = (stressed_return - baseline_return) / abs(baseline_return) * 100
        print(f"    Return Impact: {stressed_return:.2%} ({return_change:+.1f}%)")
        
        # VaR impact
        baseline_var = results['baseline_metrics']['var_95_historical']
        stressed_var = results['stressed_metrics']['var_95_historical']
        var_change = (stressed_var - baseline_var) / abs(baseline_var) * 100
        print(f"    VaR 95% Impact: {stressed_var:.2%} ({var_change:+.1f}%)")
        
        # Drawdown impact
        baseline_dd = results['baseline_metrics']['max_drawdown']
        stressed_dd = results['stressed_metrics']['max_drawdown']
        dd_change = (stressed_dd - baseline_dd) / abs(baseline_dd) * 100
        print(f"    Max Drawdown Impact: {stressed_dd:.2%} ({dd_change:+.1f}%)")
    
    print("\n" + "="*80)
    print("⚠️  DISCLAIMER: This is for research and educational purposes only.")
    print("    Not investment advice. Results may be inaccurate.")
    print("="*80)


if __name__ == "__main__":
    main()
