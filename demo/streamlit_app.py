"""Streamlit demo for Financial Stress Test Simulation."""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.market_data import MarketDataLoader, PortfolioDataLoader
from models.stress_test import StressTestModel
from models.portfolio_optimizer import PortfolioOptimizer
from backtest.portfolio_backtest import PortfolioBacktest
from utils.visualization import FinancialVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Financial Stress Test Simulation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def load_config() -> DictConfig:
    """Load configuration."""
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    return OmegaConf.load(config_path)

def generate_synthetic_data(n_periods: int = 2520, n_assets: int = 5) -> pd.DataFrame:
    """Generate synthetic market data for demo."""
    np.random.seed(42)
    
    # Generate date range
    dates = pd.date_range(start='2014-01-01', periods=n_periods, freq='D')
    
    # Asset configurations
    assets = {
        'SPY': {'expected_return': 0.08, 'volatility': 0.15, 'type': 'equity'},
        'TLT': {'expected_return': 0.03, 'volatility': 0.05, 'type': 'bond'},
        'GLD': {'expected_return': 0.05, 'volatility': 0.12, 'type': 'commodity'},
        'VTI': {'expected_return': 0.09, 'volatility': 0.16, 'type': 'equity'},
        'AGG': {'expected_return': 0.025, 'volatility': 0.04, 'type': 'bond'}
    }
    
    all_data = []
    
    for symbol, config in list(assets.items())[:n_assets]:
        # Generate returns using geometric Brownian motion
        daily_returns = np.random.normal(
            config['expected_return'] / 252,
            config['volatility'] / np.sqrt(252),
            n_periods
        )
        
        # Generate price series
        prices = 100 * np.exp(np.cumsum(daily_returns))
        
        # Create OHLCV data
        for i, (price, date) in enumerate(zip(prices, dates)):
            high_low_range = price * np.random.uniform(0.01, 0.05)
            high = price + high_low_range * np.random.uniform(0.3, 0.7)
            low = price - high_low_range * np.random.uniform(0.3, 0.7)
            open_price = price + np.random.uniform(-high_low_range/2, high_low_range/2)
            close_price = price
            volume = int(np.random.uniform(1000000, 10000000))
            
            all_data.append({
                'date': date,
                'symbol': symbol,
                'open': open_price,
                'high': high,
                'low': low,
                'close': close_price,
                'volume': volume,
                'returns': daily_returns[i],
                'asset_type': config['type']
            })
    
    df = pd.DataFrame(all_data)
    df = df.set_index(['date', 'symbol']).sort_index()
    return df

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Financial Stress Test Simulation</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ IMPORTANT DISCLAIMER</h4>
        <p><strong>This is a research and educational demonstration only.</strong></p>
        <ul>
            <li>This tool is for educational and research purposes only</li>
            <li>It is NOT investment advice and should not be used for actual investment decisions</li>
            <li>Results may be inaccurate and should not be relied upon</li>
            <li>Backtests are hypothetical and past performance does not guarantee future results</li>
            <li>Always consult with qualified financial professionals before making investment decisions</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Data source selection
    data_source = st.sidebar.selectbox(
        "Data Source",
        ["Synthetic Data", "Yahoo Finance"],
        help="Choose between synthetic data for demo or real market data"
    )
    
    # Portfolio configuration
    st.sidebar.subheader("Portfolio Settings")
    initial_capital = st.sidebar.number_input(
        "Initial Capital ($)",
        min_value=10000,
        max_value=10000000,
        value=100000,
        step=10000
    )
    
    rebalance_frequency = st.sidebar.selectbox(
        "Rebalance Frequency",
        ["monthly", "quarterly", "annually"],
        help="How often to rebalance the portfolio"
    )
    
    # Risk parameters
    st.sidebar.subheader("Risk Parameters")
    confidence_level = st.sidebar.slider(
        "VaR Confidence Level",
        min_value=0.90,
        max_value=0.99,
        value=0.95,
        step=0.01,
        help="Confidence level for Value at Risk calculations"
    )
    
    max_weight = st.sidebar.slider(
        "Maximum Asset Weight",
        min_value=0.1,
        max_value=1.0,
        value=0.4,
        step=0.05,
        help="Maximum weight for any single asset"
    )
    
    # Stress test scenarios
    st.sidebar.subheader("Stress Test Scenarios")
    run_market_crash = st.sidebar.checkbox("Market Crash (2008-style)", value=True)
    run_rate_hike = st.sidebar.checkbox("Interest Rate Shock", value=True)
    run_liquidity_crisis = st.sidebar.checkbox("Liquidity Crisis", value=True)
    
    # Main content
    if st.button("🚀 Run Stress Test Analysis", type="primary"):
        
        with st.spinner("Running stress test analysis..."):
            
            # Load configuration
            config = load_config()
            
            # Update config with user inputs
            config.portfolio.initial_value = initial_capital
            config.backtest.rebalance_frequency = rebalance_frequency
            config.model.confidence_levels = [confidence_level]
            config.optimization.constraints.max_weight = max_weight
            
            # Generate or load data
            if data_source == "Synthetic Data":
                market_data = generate_synthetic_data()
                st.success("✅ Generated synthetic market data")
            else:
                # Load real data from Yahoo Finance
                symbols = ['SPY', 'TLT', 'GLD', 'VTI', 'AGG']
                data = {}
                
                for symbol in symbols:
                    try:
                        ticker = yf.Ticker(symbol)
                        hist = ticker.history(start="2014-01-01", end="2024-01-01")
                        hist['symbol'] = symbol
                        data[symbol] = hist
                    except Exception as e:
                        st.error(f"Error loading data for {symbol}: {e}")
                        continue
                
                if data:
                    market_data = pd.concat(data.values())
                    market_data = market_data.reset_index()
                    market_data = market_data.set_index(['Date', 'symbol'])
                    market_data = market_data.rename(columns={'Date': 'date'})
                    market_data['returns'] = market_data.groupby('symbol')['Close'].pct_change()
                    st.success(f"✅ Loaded real market data for {len(data)} assets")
                else:
                    st.error("Failed to load real data, using synthetic data instead")
                    market_data = generate_synthetic_data()
            
            # Create portfolio weights (equal weight for demo)
            symbols = market_data.index.get_level_values('symbol').unique()
            weights = pd.Series(np.ones(len(symbols)) / len(symbols), index=symbols)
            
            # Initialize models
            stress_model = StressTestModel(config.model)
            optimizer = PortfolioOptimizer(config.optimization)
            backtest = PortfolioBacktest(config.backtest)
            visualizer = FinancialVisualizer(config)
            
            # Run stress tests
            st.subheader("📈 Portfolio Performance Analysis")
            
            # Calculate portfolio returns
            portfolio_returns = market_data.groupby('date')['returns'].apply(
                lambda x: (x * weights).sum()
            )
            
            # Calculate risk metrics
            risk_metrics = stress_model.calculate_risk_metrics(portfolio_returns)
            
            # Display key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Annual Return",
                    f"{risk_metrics.get('annual_return', 0):.2%}",
                    help="Annualized portfolio return"
                )
            
            with col2:
                st.metric(
                    "Volatility",
                    f"{risk_metrics.get('annual_volatility', 0):.2%}",
                    help="Annualized portfolio volatility"
                )
            
            with col3:
                st.metric(
                    "Sharpe Ratio",
                    f"{risk_metrics.get('sharpe_ratio', 0):.2f}",
                    help="Risk-adjusted return measure"
                )
            
            with col4:
                st.metric(
                    "Max Drawdown",
                    f"{risk_metrics.get('max_drawdown', 0):.2%}",
                    help="Maximum peak-to-trough decline"
                )
            
            # VaR and ES metrics
            st.subheader("🎯 Risk Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    f"VaR {confidence_level:.0%}",
                    f"{risk_metrics.get(f'var_{int(confidence_level*100)}_historical', 0):.2%}",
                    help="Value at Risk"
                )
            
            with col2:
                st.metric(
                    f"ES {confidence_level:.0%}",
                    f"{risk_metrics.get(f'es_{int(confidence_level*100)}', 0):.2%}",
                    help="Expected Shortfall"
                )
            
            with col3:
                st.metric(
                    "Sortino Ratio",
                    f"{risk_metrics.get('sortino_ratio', 0):.2f}",
                    help="Downside risk-adjusted return"
                )
            
            with col4:
                st.metric(
                    "Calmar Ratio",
                    f"{risk_metrics.get('calmar_ratio', 0):.2f}",
                    help="Return to max drawdown ratio"
                )
            
            # Stress test results
            if run_market_crash or run_rate_hike or run_liquidity_crisis:
                st.subheader("⚡ Stress Test Results")
                
                # Run stress tests
                stress_scenarios = {}
                if run_market_crash:
                    stress_scenarios['market_crash'] = {
                        'stock_shock': -0.30,
                        'bond_shock': -0.10,
                        'volatility_multiplier': 2.0,
                        'correlation_increase': 0.3
                    }
                
                if run_rate_hike:
                    stress_scenarios['interest_rate_hike'] = {
                        'stock_shock': -0.15,
                        'bond_shock': -0.20,
                        'volatility_multiplier': 1.5,
                        'correlation_increase': 0.2
                    }
                
                if run_liquidity_crisis:
                    stress_scenarios['liquidity_crisis'] = {
                        'stock_shock': -0.25,
                        'bond_shock': -0.05,
                        'volatility_multiplier': 3.0,
                        'correlation_increase': 0.4
                    }
                
                stress_results = {}
                for scenario_name, scenario_config in stress_scenarios.items():
                    stressed_returns = stress_model._apply_stress_shocks(
                        portfolio_returns, weights, scenario_config
                    )
                    stressed_metrics = stress_model.calculate_risk_metrics(stressed_returns)
                    baseline_metrics = stress_model.calculate_risk_metrics(portfolio_returns)
                    impact = stress_model._calculate_stress_impact(baseline_metrics, stressed_metrics)
                    
                    stress_results[scenario_name] = {
                        'scenario_config': scenario_config,
                        'stressed_metrics': stressed_metrics,
                        'baseline_metrics': baseline_metrics,
                        'impact': impact
                    }
                
                # Display stress test results
                for scenario_name, results in stress_results.items():
                    st.write(f"**{scenario_name.replace('_', ' ').title()}**")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        baseline_return = results['baseline_metrics']['annual_return']
                        stressed_return = results['stressed_metrics']['annual_return']
                        return_change = (stressed_return - baseline_return) / abs(baseline_return) * 100
                        
                        st.metric(
                            "Return Impact",
                            f"{stressed_return:.2%}",
                            f"{return_change:+.1f}%",
                            help="Portfolio return under stress scenario"
                        )
                    
                    with col2:
                        baseline_var = results['baseline_metrics'][f'var_{int(confidence_level*100)}_historical']
                        stressed_var = results['stressed_metrics'][f'var_{int(confidence_level*100)}_historical']
                        var_change = (stressed_var - baseline_var) / abs(baseline_var) * 100
                        
                        st.metric(
                            f"VaR {confidence_level:.0%} Impact",
                            f"{stressed_var:.2%}",
                            f"{var_change:+.1f}%",
                            help="Value at Risk under stress scenario"
                        )
                    
                    with col3:
                        baseline_dd = results['baseline_metrics']['max_drawdown']
                        stressed_dd = results['stressed_metrics']['max_drawdown']
                        dd_change = (stressed_dd - baseline_dd) / abs(baseline_dd) * 100
                        
                        st.metric(
                            "Max Drawdown Impact",
                            f"{stressed_dd:.2%}",
                            f"{dd_change:+.1f}%",
                            help="Maximum drawdown under stress scenario"
                        )
            
            # Portfolio allocation
            st.subheader("📊 Portfolio Allocation")
            
            # Create pie chart for portfolio weights
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.pie(weights.values, labels=weights.index, autopct='%1.1f%%', startangle=90)
            ax.set_title('Current Portfolio Allocation')
            st.pyplot(fig)
            
            # Performance visualization
            st.subheader("📈 Performance Visualization")
            
            # Calculate cumulative returns
            cumulative_returns = (1 + portfolio_returns).cumprod()
            
            # Plot performance
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Portfolio value
            portfolio_values = initial_capital * cumulative_returns
            ax1.plot(cumulative_returns.index, portfolio_values, linewidth=2, color='blue')
            ax1.set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
            ax1.grid(True, alpha=0.3)
            
            # Drawdown
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            ax2.fill_between(cumulative_returns.index, drawdown * 100, 0, alpha=0.7, color='red')
            ax2.set_title('Drawdown Analysis', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Drawdown (%)', fontsize=12)
            ax2.set_xlabel('Date', fontsize=12)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Risk metrics comparison
            if stress_results:
                st.subheader("⚡ Stress Test Impact Comparison")
                
                # Create comparison chart
                scenarios = list(stress_results.keys())
                metrics = ['annual_return', f'var_{int(confidence_level*100)}_historical', 'max_drawdown']
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                for i, metric in enumerate(metrics):
                    baseline_values = [stress_results[s]['baseline_metrics'][metric] for s in scenarios]
                    stressed_values = [stress_results[s]['stressed_metrics'][metric] for s in scenarios]
                    
                    x = np.arange(len(scenarios))
                    width = 0.35
                    
                    axes[i].bar(x - width/2, baseline_values, width, label='Baseline', alpha=0.8)
                    axes[i].bar(x + width/2, stressed_values, width, label='Stressed', alpha=0.8)
                    
                    axes[i].set_title(metric.replace('_', ' ').title(), fontweight='bold')
                    axes[i].set_xticks(x)
                    axes[i].set_xticklabels([s.replace('_', ' ').title() for s in scenarios], rotation=45)
                    axes[i].legend()
                    axes[i].grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)
            
            st.success("✅ Stress test analysis completed!")
            
            # Additional information
            st.subheader("ℹ️ Additional Information")
            st.info("""
            **About this Analysis:**
            - This stress test simulation applies various market shocks to assess portfolio resilience
            - Results are based on historical data patterns and statistical models
            - The analysis includes Value at Risk (VaR), Expected Shortfall (ES), and drawdown metrics
            - Stress scenarios are hypothetical and based on historical market events
            
            **Key Metrics Explained:**
            - **VaR (Value at Risk)**: The maximum expected loss over a given time period at a specified confidence level
            - **ES (Expected Shortfall)**: The average loss beyond the VaR threshold
            - **Sharpe Ratio**: Risk-adjusted return measure (higher is better)
            - **Sortino Ratio**: Downside risk-adjusted return measure
            - **Calmar Ratio**: Return to maximum drawdown ratio
            - **Maximum Drawdown**: The largest peak-to-trough decline in portfolio value
            """)

if __name__ == "__main__":
    main()
