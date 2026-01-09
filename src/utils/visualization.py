"""Visualization utilities for financial stress testing results."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class FinancialVisualizer:
    """Comprehensive visualization for financial stress testing."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize financial visualizer.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        self.assets_dir = Path(config.paths.assets_dir)
        self.assets_dir.mkdir(exist_ok=True)
        
        # Set up plotting parameters
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
    
    def plot_portfolio_performance(self, portfolio_history: pd.DataFrame, 
                                 benchmark_data: Optional[pd.DataFrame] = None,
                                 save_path: Optional[str] = None) -> None:
        """Plot portfolio performance over time.
        
        Args:
            portfolio_history: Portfolio performance history.
            benchmark_data: Benchmark data (optional).
            save_path: Path to save the plot.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot portfolio value
        ax1.plot(portfolio_history.index, portfolio_history['portfolio_value'], 
                label='Portfolio', linewidth=2, color='blue')
        
        if benchmark_data is not None:
            benchmark_values = benchmark_data['close'] / benchmark_data['close'].iloc[0] * self.config.portfolio.initial_value
            ax1.plot(benchmark_data.index, benchmark_values, 
                    label='Benchmark', linewidth=2, color='red', alpha=0.7)
        
        ax1.set_title('Portfolio Performance Over Time', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot returns
        returns = portfolio_history['portfolio_value'].pct_change()
        ax2.plot(portfolio_history.index, returns, alpha=0.7, color='green')
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.set_title('Portfolio Returns', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Daily Returns', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_drawdown_analysis(self, portfolio_history: pd.DataFrame,
                              save_path: Optional[str] = None) -> None:
        """Plot drawdown analysis.
        
        Args:
            portfolio_history: Portfolio performance history.
            save_path: Path to save the plot.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Calculate drawdown
        portfolio_values = portfolio_history['portfolio_value']
        cumulative_returns = portfolio_values / portfolio_values.iloc[0]
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        
        # Plot portfolio value with drawdown periods highlighted
        ax1.plot(portfolio_history.index, cumulative_returns, 
                label='Portfolio', linewidth=2, color='blue')
        ax1.plot(portfolio_history.index, running_max, 
                label='Peak', linewidth=1, color='red', alpha=0.7)
        
        # Highlight drawdown periods
        drawdown_periods = drawdown < 0
        if drawdown_periods.any():
            ax1.fill_between(portfolio_history.index, cumulative_returns, running_max,
                           where=drawdown_periods, alpha=0.3, color='red', 
                           label='Drawdown Periods')
        
        ax1.set_title('Portfolio Performance with Drawdown Analysis', 
                     fontsize=14, fontweight='bold')
        ax1.set_ylabel('Cumulative Returns', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot drawdown percentage
        ax2.fill_between(portfolio_history.index, drawdown * 100, 0,
                        alpha=0.7, color='red')
        ax2.set_title('Drawdown Percentage', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Add maximum drawdown annotation
        max_dd_idx = drawdown.idxmin()
        max_dd_value = drawdown.min() * 100
        ax2.annotate(f'Max DD: {max_dd_value:.2f}%', 
                    xy=(max_dd_idx, max_dd_value),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_risk_metrics(self, risk_metrics: Dict[str, float],
                          save_path: Optional[str] = None) -> None:
        """Plot risk metrics comparison.
        
        Args:
            risk_metrics: Dictionary of risk metrics.
            save_path: Path to save the plot.
        """
        # Categorize metrics
        performance_metrics = ['annual_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio']
        risk_metrics_list = ['annual_volatility', 'max_drawdown', 'var_95', 'var_99']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Performance metrics
        perf_values = [risk_metrics.get(metric, 0) for metric in performance_metrics]
        perf_labels = [metric.replace('_', ' ').title() for metric in performance_metrics]
        
        bars1 = ax1.bar(perf_labels, perf_values, color=['green', 'blue', 'purple', 'orange'])
        ax1.set_title('Performance Metrics', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Value', fontsize=12)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars1, perf_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Risk metrics
        risk_values = [abs(risk_metrics.get(metric, 0)) for metric in risk_metrics_list]
        risk_labels = [metric.replace('_', ' ').title() for metric in risk_metrics_list]
        
        bars2 = ax2.bar(risk_labels, risk_values, color=['red', 'darkred', 'orange', 'darkorange'])
        ax2.set_title('Risk Metrics', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Value', fontsize=12)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars2, risk_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_stress_test_results(self, stress_results: Dict[str, Any],
                               save_path: Optional[str] = None) -> None:
        """Plot stress test results.
        
        Args:
            stress_results: Stress test results dictionary.
            save_path: Path to save the plot.
        """
        n_scenarios = len(stress_results)
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        scenario_names = list(stress_results.keys())
        
        # Plot 1: Portfolio value impact
        ax1 = axes[0]
        baseline_value = 100000  # Initial portfolio value
        
        for i, scenario in enumerate(scenario_names):
            stressed_value = baseline_value * (1 + stress_results[scenario]['impact'].get('annual_return_change_pct', 0) / 100)
            ax1.bar(scenario.replace('_', ' ').title(), stressed_value, 
                   color=plt.cm.RdYlBu_r(i / n_scenarios))
        
        ax1.set_title('Portfolio Value After Stress Test', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: VaR impact
        ax2 = axes[1]
        var_95_changes = []
        var_99_changes = []
        
        for scenario in scenario_names:
            impact = stress_results[scenario]['impact']
            var_95_changes.append(impact.get('var_95_change_pct', 0))
            var_99_changes.append(impact.get('var_99_change_pct', 0))
        
        x = np.arange(len(scenario_names))
        width = 0.35
        
        ax2.bar(x - width/2, var_95_changes, width, label='VaR 95%', alpha=0.8)
        ax2.bar(x + width/2, var_99_changes, width, label='VaR 99%', alpha=0.8)
        
        ax2.set_title('VaR Impact by Scenario', fontsize=14, fontweight='bold')
        ax2.set_ylabel('VaR Change (%)', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels([s.replace('_', ' ').title() for s in scenario_names], rotation=45)
        ax2.legend()
        
        # Plot 3: Maximum Drawdown impact
        ax3 = axes[2]
        max_dd_changes = [stress_results[scenario]['impact'].get('max_drawdown_change_pct', 0) 
                         for scenario in scenario_names]
        
        bars = ax3.bar(range(len(scenario_names)), max_dd_changes, 
                      color=['red', 'orange', 'yellow', 'green'][:len(scenario_names)])
        ax3.set_title('Maximum Drawdown Impact', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Max Drawdown Change (%)', fontsize=12)
        ax3.set_xticks(range(len(scenario_names)))
        ax3.set_xticklabels([s.replace('_', ' ').title() for s in scenario_names], rotation=45)
        
        # Plot 4: Sharpe ratio impact
        ax4 = axes[3]
        sharpe_changes = [stress_results[scenario]['impact'].get('sharpe_ratio_change_pct', 0) 
                         for scenario in scenario_names]
        
        colors = ['red' if x < 0 else 'green' for x in sharpe_changes]
        bars = ax4.bar(range(len(scenario_names)), sharpe_changes, color=colors, alpha=0.7)
        ax4.set_title('Sharpe Ratio Impact', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Sharpe Ratio Change (%)', fontsize=12)
        ax4.set_xticks(range(len(scenario_names)))
        ax4.set_xticklabels([s.replace('_', ' ').title() for s in scenario_names], rotation=45)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_efficient_frontier(self, efficient_frontier: Dict[str, np.ndarray],
                               optimal_portfolio: Optional[Dict[str, float]] = None,
                               save_path: Optional[str] = None) -> None:
        """Plot efficient frontier.
        
        Args:
            efficient_frontier: Efficient frontier data.
            optimal_portfolio: Optimal portfolio data (optional).
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot efficient frontier
        ax.plot(efficient_frontier['volatilities'] * 100, 
               efficient_frontier['returns'] * 100,
               'b-', linewidth=2, label='Efficient Frontier')
        
        # Plot optimal portfolio if provided
        if optimal_portfolio:
            ax.scatter(optimal_portfolio['volatility'] * 100,
                      optimal_portfolio['expected_return'] * 100,
                      color='red', s=100, marker='*', 
                      label='Optimal Portfolio', zorder=5)
        
        ax.set_xlabel('Volatility (%)', fontsize=12)
        ax.set_ylabel('Expected Return (%)', fontsize=12)
        ax.set_title('Efficient Frontier', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_heatmap(self, returns: pd.DataFrame,
                               save_path: Optional[str] = None) -> None:
        """Plot correlation heatmap of asset returns.
        
        Args:
            returns: Asset returns DataFrame.
            save_path: Path to save the plot.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Calculate correlation matrix
        correlation_matrix = returns.corr()
        
        # Create heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0,
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        
        ax.set_title('Asset Returns Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_rolling_metrics(self, rolling_metrics: pd.DataFrame,
                            save_path: Optional[str] = None) -> None:
        """Plot rolling performance metrics.
        
        Args:
            rolling_metrics: Rolling metrics DataFrame.
            save_path: Path to save the plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Rolling returns
        axes[0, 0].plot(rolling_metrics.index, rolling_metrics['rolling_return'] * 100)
        axes[0, 0].set_title('Rolling Annualized Returns', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Returns (%)', fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Rolling volatility
        axes[0, 1].plot(rolling_metrics.index, rolling_metrics['rolling_volatility'] * 100)
        axes[0, 1].set_title('Rolling Volatility', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Volatility (%)', fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Rolling Sharpe ratio
        axes[1, 0].plot(rolling_metrics.index, rolling_metrics['rolling_sharpe'])
        axes[1, 0].set_title('Rolling Sharpe Ratio', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Sharpe Ratio', fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Rolling maximum drawdown
        axes[1, 1].plot(rolling_metrics.index, rolling_metrics['rolling_max_drawdown'] * 100)
        axes[1, 1].set_title('Rolling Maximum Drawdown', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Drawdown (%)', fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_performance_dashboard(self, backtest_results: Dict[str, Any],
                                  save_path: Optional[str] = None) -> None:
        """Create a comprehensive performance dashboard.
        
        Args:
            backtest_results: Backtest results dictionary.
            save_path: Path to save the plot.
        """
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Portfolio performance
        ax1 = fig.add_subplot(gs[0, :2])
        portfolio_history = backtest_results['portfolio_history']
        ax1.plot(portfolio_history.index, portfolio_history['portfolio_value'], 
                linewidth=2, color='blue')
        ax1.set_title('Portfolio Performance', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        ax2 = fig.add_subplot(gs[0, 2:])
        portfolio_values = portfolio_history['portfolio_value']
        cumulative_returns = portfolio_values / portfolio_values.iloc[0]
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        ax2.fill_between(portfolio_history.index, drawdown * 100, 0, alpha=0.7, color='red')
        ax2.set_title('Drawdown Analysis', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Performance metrics
        ax3 = fig.add_subplot(gs[1, :2])
        metrics = backtest_results['performance_metrics']
        metric_names = ['annual_return', 'sharpe_ratio', 'max_drawdown', 'var_95']
        metric_values = [metrics.get(name, 0) for name in metric_names]
        metric_labels = [name.replace('_', ' ').title() for name in metric_names]
        
        bars = ax3.bar(metric_labels, metric_values, 
                      color=['green', 'blue', 'red', 'orange'])
        ax3.set_title('Key Performance Metrics', fontsize=14, fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        
        # Risk metrics
        ax4 = fig.add_subplot(gs[1, 2:])
        risk_names = ['annual_volatility', 'sortino_ratio', 'calmar_ratio']
        risk_values = [metrics.get(name, 0) for name in risk_names]
        risk_labels = [name.replace('_', ' ').title() for name in risk_names]
        
        bars = ax4.bar(risk_labels, risk_values, 
                      color=['purple', 'cyan', 'yellow'])
        ax4.set_title('Risk Metrics', fontsize=14, fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)
        
        # Portfolio weights (if available)
        ax5 = fig.add_subplot(gs[2, :])
        if 'weights' in portfolio_history.columns:
            # Plot latest weights
            latest_weights = portfolio_history['weights'].iloc[-1]
            ax5.pie(latest_weights.values, labels=latest_weights.index, autopct='%1.1f%%')
            ax5.set_title('Current Portfolio Allocation', fontsize=14, fontweight='bold')
        
        # Trade analysis (if available)
        ax6 = fig.add_subplot(gs[3, :])
        if 'trade_history' in backtest_results and len(backtest_results['trade_history']) > 0:
            trade_history = backtest_results['trade_history']
            trade_counts = trade_history['asset'].value_counts()
            ax6.bar(trade_counts.index, trade_counts.values)
            ax6.set_title('Trading Activity by Asset', fontsize=14, fontweight='bold')
            ax6.set_ylabel('Number of Trades', fontsize=12)
            ax6.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Financial Stress Test Dashboard', fontsize=18, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
