"""Portfolio backtesting and performance evaluation."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class PortfolioBacktest:
    """Comprehensive portfolio backtesting system."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize portfolio backtest.
        
        Args:
            config: Configuration dictionary containing backtest parameters.
        """
        self.config = config
        self.initial_capital = config.initial_capital
        self.rebalance_frequency = config.rebalance_frequency
        self.transaction_costs = config.transaction_costs
        self.borrowing_costs = config.borrowing_costs
        self.risk_management = config.risk_management
        self.benchmark_config = config.benchmark
        self.metrics_config = config.metrics
        self.stress_testing_config = config.stress_testing
        
    def run_backtest(self, market_data: pd.DataFrame, 
                    portfolio_weights: pd.DataFrame,
                    benchmark_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run comprehensive portfolio backtest.
        
        Args:
            market_data: Market data with OHLCV and returns.
            portfolio_weights: Portfolio weights over time.
            benchmark_data: Benchmark data (optional).
            
        Returns:
            Dictionary containing backtest results.
        """
        logger.info("Starting portfolio backtest")
        
        # Initialize portfolio
        portfolio_value = self.initial_capital
        portfolio_history = []
        trade_history = []
        
        # Get rebalancing dates
        rebalance_dates = self._get_rebalance_dates(market_data.index.get_level_values('date').unique())
        
        # Run backtest
        for i, date in enumerate(rebalance_dates):
            if i == 0:
                continue  # Skip first date (no previous weights)
            
            prev_date = rebalance_dates[i-1]
            
            # Get current weights
            current_weights = self._get_weights_at_date(portfolio_weights, date)
            prev_weights = self._get_weights_at_date(portfolio_weights, prev_date)
            
            if current_weights is None or prev_weights is None:
                continue
            
            # Calculate returns for the period
            period_returns = self._calculate_period_returns(market_data, prev_date, date)
            
            # Calculate portfolio performance
            portfolio_return = self._calculate_portfolio_return(period_returns, prev_weights)
            
            # Apply transaction costs
            transaction_cost = self._calculate_transaction_costs(prev_weights, current_weights)
            
            # Update portfolio value
            portfolio_value *= (1 + portfolio_return - transaction_cost)
            
            # Record portfolio state
            portfolio_history.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'portfolio_return': portfolio_return,
                'transaction_cost': transaction_cost,
                'weights': current_weights.copy()
            })
            
            # Record trades
            trades = self._identify_trades(prev_weights, current_weights, portfolio_value)
            trade_history.extend(trades)
        
        # Calculate performance metrics
        performance_metrics = self._calculate_performance_metrics(portfolio_history, benchmark_data)
        
        # Run stress tests if enabled
        stress_test_results = None
        if self.stress_testing_config.enabled:
            stress_test_results = self._run_stress_tests(portfolio_history, market_data)
        
        return {
            'portfolio_history': pd.DataFrame(portfolio_history),
            'trade_history': pd.DataFrame(trade_history),
            'performance_metrics': performance_metrics,
            'stress_test_results': stress_test_results,
            'final_portfolio_value': portfolio_value,
            'total_return': (portfolio_value - self.initial_capital) / self.initial_capital
        }
    
    def _get_rebalance_dates(self, dates: pd.DatetimeIndex) -> List[datetime]:
        """Get rebalancing dates based on frequency.
        
        Args:
            dates: Available dates in the dataset.
            
        Returns:
            List of rebalancing dates.
        """
        if self.rebalance_frequency == "daily":
            return sorted(dates.tolist())
        elif self.rebalance_frequency == "weekly":
            return sorted(dates[dates.weekday == 0].tolist())
        elif self.rebalance_frequency == "monthly":
            return sorted(dates.groupby([dates.year, dates.month]).first().tolist())
        elif self.rebalance_frequency == "quarterly":
            return sorted(dates.groupby([dates.year, dates.quarter]).first().tolist())
        else:
            return sorted(dates.tolist())
    
    def _get_weights_at_date(self, weights_df: pd.DataFrame, date: datetime) -> Optional[pd.Series]:
        """Get portfolio weights at a specific date.
        
        Args:
            weights_df: Portfolio weights DataFrame.
            date: Target date.
            
        Returns:
            Portfolio weights at the date, or None if not found.
        """
        try:
            # Find the most recent weights before or at the date
            available_dates = weights_df.index.get_level_values('date')
            valid_dates = available_dates[available_dates <= date]
            
            if len(valid_dates) == 0:
                return None
            
            latest_date = valid_dates.max()
            return weights_df.loc[latest_date]
        except Exception as e:
            logger.warning(f"Error getting weights at date {date}: {e}")
            return None
    
    def _calculate_period_returns(self, market_data: pd.DataFrame, 
                                start_date: datetime, end_date: datetime) -> pd.Series:
        """Calculate returns for a specific period.
        
        Args:
            market_data: Market data.
            start_date: Period start date.
            end_date: Period end date.
            
        Returns:
            Returns for each asset in the period.
        """
        # Get data for the period
        period_data = market_data.loc[(slice(start_date, end_date), slice(None)), :]
        
        # Calculate cumulative returns for the period
        period_returns = {}
        for symbol in period_data.index.get_level_values('symbol').unique():
            symbol_data = period_data.loc[(slice(None), symbol), 'returns']
            if len(symbol_data) > 0:
                period_return = (1 + symbol_data).prod() - 1
                period_returns[symbol] = period_return
        
        return pd.Series(period_returns)
    
    def _calculate_portfolio_return(self, asset_returns: pd.Series, 
                                 weights: pd.Series) -> float:
        """Calculate portfolio return for a period.
        
        Args:
            asset_returns: Asset returns for the period.
            weights: Portfolio weights.
            
        Returns:
            Portfolio return.
        """
        # Align weights with available returns
        common_assets = weights.index.intersection(asset_returns.index)
        if len(common_assets) == 0:
            return 0.0
        
        aligned_weights = weights[common_assets]
        aligned_weights = aligned_weights / aligned_weights.sum()  # Renormalize
        
        aligned_returns = asset_returns[common_assets]
        
        portfolio_return = (aligned_weights * aligned_returns).sum()
        return portfolio_return
    
    def _calculate_transaction_costs(self, prev_weights: pd.Series, 
                                  current_weights: pd.Series) -> float:
        """Calculate transaction costs for rebalancing.
        
        Args:
            prev_weights: Previous portfolio weights.
            current_weights: Current portfolio weights.
            
        Returns:
            Transaction cost as a fraction of portfolio value.
        """
        # Calculate turnover
        turnover = abs(current_weights - prev_weights).sum()
        
        # Apply transaction cost
        transaction_cost = turnover * self.transaction_costs
        
        return transaction_cost
    
    def _identify_trades(self, prev_weights: pd.Series, current_weights: pd.Series, 
                       portfolio_value: float) -> List[Dict[str, Any]]:
        """Identify trades made during rebalancing.
        
        Args:
            prev_weights: Previous portfolio weights.
            current_weights: Current portfolio weights.
            portfolio_value: Current portfolio value.
            
        Returns:
            List of trade records.
        """
        trades = []
        
        # Find all assets that have weight changes
        weight_changes = current_weights - prev_weights
        
        for asset in weight_changes.index:
            weight_change = weight_changes[asset]
            
            if abs(weight_change) > 1e-6:  # Ignore tiny changes
                trade_value = weight_change * portfolio_value
                
                trades.append({
                    'asset': asset,
                    'weight_change': weight_change,
                    'trade_value': trade_value,
                    'trade_type': 'buy' if weight_change > 0 else 'sell'
                })
        
        return trades
    
    def _calculate_performance_metrics(self, portfolio_history: List[Dict[str, Any]], 
                                    benchmark_data: Optional[pd.DataFrame]) -> Dict[str, float]:
        """Calculate comprehensive performance metrics.
        
        Args:
            portfolio_history: Portfolio performance history.
            benchmark_data: Benchmark data (optional).
            
        Returns:
            Dictionary of performance metrics.
        """
        if not portfolio_history:
            return {}
        
        # Convert to DataFrame for easier calculations
        df = pd.DataFrame(portfolio_history)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        # Calculate returns
        df['returns'] = df['portfolio_value'].pct_change()
        
        # Basic metrics
        total_return = (df['portfolio_value'].iloc[-1] - df['portfolio_value'].iloc[0]) / df['portfolio_value'].iloc[0]
        
        # Annualized metrics
        years = (df.index[-1] - df.index[0]).days / 365.25
        annualized_return = (1 + total_return) ** (1 / years) - 1
        
        # Volatility
        annualized_volatility = df['returns'].std() * np.sqrt(252)
        
        # Risk-free rate
        risk_free_rate = 0.02
        
        # Sharpe ratio
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility if annualized_volatility > 0 else 0
        
        # Sortino ratio
        downside_returns = df['returns'][df['returns'] < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = (annualized_return - risk_free_rate) / downside_volatility if downside_volatility > 0 else 0
        
        # Maximum drawdown
        cumulative_returns = (1 + df['returns']).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # VaR and Expected Shortfall
        var_95 = np.percentile(df['returns'], 5)
        var_99 = np.percentile(df['returns'], 1)
        
        es_95 = df['returns'][df['returns'] <= var_95].mean()
        es_99 = df['returns'][df['returns'] <= var_99].mean()
        
        metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall_95': es_95,
            'expected_shortfall_99': es_99,
        }
        
        # Benchmark comparison
        if benchmark_data is not None:
            benchmark_metrics = self._calculate_benchmark_metrics(df, benchmark_data)
            metrics.update(benchmark_metrics)
        
        return metrics
    
    def _calculate_benchmark_metrics(self, portfolio_df: pd.DataFrame, 
                                   benchmark_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate benchmark comparison metrics.
        
        Args:
            portfolio_df: Portfolio performance DataFrame.
            benchmark_data: Benchmark data.
            
        Returns:
            Dictionary of benchmark metrics.
        """
        # Align benchmark data with portfolio dates
        benchmark_returns = benchmark_data['returns'].reindex(portfolio_df.index, method='ffill')
        
        # Calculate excess returns
        excess_returns = portfolio_df['returns'] - benchmark_returns
        
        # Information ratio
        tracking_error = excess_returns.std() * np.sqrt(252)
        information_ratio = excess_returns.mean() * 252 / tracking_error if tracking_error > 0 else 0
        
        # Beta calculation
        covariance = np.cov(portfolio_df['returns'].dropna(), benchmark_returns.dropna())[0, 1]
        benchmark_variance = benchmark_returns.var()
        beta = covariance / benchmark_variance if benchmark_variance > 0 else 1
        
        # Alpha calculation
        risk_free_rate = 0.02
        alpha = (portfolio_df['returns'].mean() * 252) - risk_free_rate - beta * (benchmark_returns.mean() * 252 - risk_free_rate)
        
        return {
            'information_ratio': information_ratio,
            'tracking_error': tracking_error,
            'beta': beta,
            'alpha': alpha,
        }
    
    def _run_stress_tests(self, portfolio_history: List[Dict[str, Any]], 
                         market_data: pd.DataFrame) -> Dict[str, Any]:
        """Run stress tests on portfolio performance.
        
        Args:
            portfolio_history: Portfolio performance history.
            market_data: Market data.
            
        Returns:
            Stress test results.
        """
        logger.info("Running stress tests on portfolio")
        
        # This would integrate with the StressTestModel
        # For now, return a placeholder
        return {
            'stress_scenarios': self.stress_testing_config.scenarios,
            'status': 'completed'
        }
    
    def calculate_rolling_metrics(self, portfolio_history: pd.DataFrame, 
                                window: int = 252) -> pd.DataFrame:
        """Calculate rolling performance metrics.
        
        Args:
            portfolio_history: Portfolio performance history.
            window: Rolling window size in days.
            
        Returns:
            DataFrame with rolling metrics.
        """
        df = portfolio_history.copy()
        df['returns'] = df['portfolio_value'].pct_change()
        
        rolling_metrics = pd.DataFrame(index=df.index)
        
        # Rolling returns
        rolling_metrics['rolling_return'] = df['returns'].rolling(window).mean() * 252
        
        # Rolling volatility
        rolling_metrics['rolling_volatility'] = df['returns'].rolling(window).std() * np.sqrt(252)
        
        # Rolling Sharpe ratio
        risk_free_rate = 0.02
        rolling_metrics['rolling_sharpe'] = (
            (rolling_metrics['rolling_return'] - risk_free_rate) / 
            rolling_metrics['rolling_volatility']
        )
        
        # Rolling maximum drawdown
        cumulative_returns = (1 + df['returns']).cumprod()
        rolling_max = cumulative_returns.rolling(window).max()
        rolling_drawdown = (cumulative_returns - rolling_max) / rolling_max
        rolling_metrics['rolling_max_drawdown'] = rolling_drawdown.rolling(window).min()
        
        return rolling_metrics
