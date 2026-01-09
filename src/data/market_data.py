"""Data loading and preprocessing module for financial stress testing."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yfinance as yf
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class DataLoader(ABC):
    """Abstract base class for data loaders."""

    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        """Load market data."""
        pass

    @abstractmethod
    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the loaded data."""
        pass


class MarketDataLoader(DataLoader):
    """Market data loader with support for multiple data sources."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize the market data loader.
        
        Args:
            config: Configuration dictionary containing data source settings.
        """
        self.config = config
        self.source = config.get("source", "synthetic")
        
    def load_data(self) -> pd.DataFrame:
        """Load market data based on the configured source.
        
        Returns:
            DataFrame with market data (OHLCV format).
        """
        if self.source == "synthetic":
            return self._generate_synthetic_data()
        elif self.source == "yahoo":
            return self._load_yahoo_data()
        elif self.source == "csv":
            return self._load_csv_data()
        else:
            raise ValueError(f"Unsupported data source: {self.source}")
    
    def _generate_synthetic_data(self) -> pd.DataFrame:
        """Generate synthetic market data for testing purposes.
        
        Returns:
            DataFrame with synthetic OHLCV data.
        """
        logger.info("Generating synthetic market data")
        
        synthetic_config = self.config.synthetic
        n_periods = synthetic_config.n_periods
        start_date = pd.to_datetime(synthetic_config.start_date)
        
        # Generate date range
        dates = pd.date_range(start=start_date, periods=n_periods, freq='D')
        
        all_data = []
        
        for asset_config in synthetic_config.assets:
            symbol = asset_config.name
            expected_return = asset_config.expected_return
            volatility = asset_config.volatility
            asset_type = asset_config.asset_type
            
            # Generate daily returns using geometric Brownian motion
            daily_returns = np.random.normal(
                expected_return / 252,  # Annual to daily
                volatility / np.sqrt(252),  # Annual to daily
                n_periods
            )
            
            # Add some autocorrelation and volatility clustering
            returns = self._add_volatility_clustering(daily_returns)
            
            # Generate price series
            prices = 100 * np.exp(np.cumsum(returns))
            
            # Generate OHLCV data
            asset_data = self._generate_ohlcv(prices, symbol, dates)
            asset_data['asset_type'] = asset_type
            
            all_data.append(asset_data)
        
        # Combine all assets
        df = pd.concat(all_data, ignore_index=True)
        df = df.set_index(['date', 'symbol']).sort_index()
        
        logger.info(f"Generated synthetic data for {len(synthetic_config.assets)} assets")
        return df
    
    def _add_volatility_clustering(self, returns: np.ndarray) -> np.ndarray:
        """Add volatility clustering to returns using GARCH-like behavior.
        
        Args:
            returns: Raw returns array.
            
        Returns:
            Returns with volatility clustering.
        """
        # Simple GARCH(1,1) model
        alpha = 0.1
        beta = 0.85
        omega = 0.0001
        
        n = len(returns)
        variance = np.zeros(n)
        variance[0] = np.var(returns)
        
        for i in range(1, n):
            variance[i] = omega + alpha * returns[i-1]**2 + beta * variance[i-1]
        
        # Scale returns by volatility
        scaled_returns = returns * np.sqrt(variance) / np.std(returns)
        return scaled_returns
    
    def _generate_ohlcv(self, prices: np.ndarray, symbol: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Generate OHLCV data from price series.
        
        Args:
            prices: Price series.
            symbol: Asset symbol.
            dates: Date index.
            
        Returns:
            DataFrame with OHLCV data.
        """
        n = len(prices)
        
        # Generate realistic OHLCV
        high_low_range = np.random.uniform(0.01, 0.05, n)  # 1-5% daily range
        volume_base = np.random.uniform(1000000, 10000000, n)  # Base volume
        
        data = []
        for i, (price, date) in enumerate(zip(prices, dates)):
            # Generate OHLC
            daily_range = price * high_low_range[i]
            high = price + daily_range * np.random.uniform(0.3, 0.7)
            low = price - daily_range * np.random.uniform(0.3, 0.7)
            open_price = price + np.random.uniform(-daily_range/2, daily_range/2)
            close_price = price
            
            # Ensure OHLC consistency
            high = max(high, open_price, close_price)
            low = min(low, open_price, close_price)
            
            # Generate volume (higher on volatile days)
            volatility_factor = abs(np.random.normal(0, 1))
            volume = int(volume_base[i] * (1 + volatility_factor))
            
            data.append({
                'date': date,
                'symbol': symbol,
                'open': open_price,
                'high': high,
                'low': low,
                'close': close_price,
                'volume': volume
            })
        
        return pd.DataFrame(data)
    
    def _load_yahoo_data(self) -> pd.DataFrame:
        """Load data from Yahoo Finance.
        
        Returns:
            DataFrame with OHLCV data from Yahoo Finance.
        """
        logger.info("Loading data from Yahoo Finance")
        
        yahoo_config = self.config.yahoo
        symbols = yahoo_config.symbols
        start_date = yahoo_config.start_date
        end_date = yahoo_config.end_date
        interval = yahoo_config.interval
        
        all_data = []
        
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(
                    start=start_date,
                    end=end_date,
                    interval=interval
                )
                
                if data.empty:
                    logger.warning(f"No data found for symbol: {symbol}")
                    continue
                
                # Reset index and add symbol
                data = data.reset_index()
                data['symbol'] = symbol
                data = data.rename(columns={'Date': 'date'})
                
                all_data.append(data)
                logger.info(f"Loaded {len(data)} records for {symbol}")
                
            except Exception as e:
                logger.error(f"Error loading data for {symbol}: {e}")
                continue
        
        if not all_data:
            raise ValueError("No data could be loaded from Yahoo Finance")
        
        df = pd.concat(all_data, ignore_index=True)
        df = df.set_index(['date', 'symbol']).sort_index()
        
        return df
    
    def _load_csv_data(self) -> pd.DataFrame:
        """Load data from CSV file.
        
        Returns:
            DataFrame with OHLCV data from CSV.
        """
        logger.info("Loading data from CSV file")
        
        csv_config = self.config.csv
        file_path = Path(csv_config.file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Rename columns if needed
        column_mapping = {
            csv_config.date_column: 'date',
            csv_config.symbol_column: 'symbol'
        }
        
        df = df.rename(columns=column_mapping)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index(['date', 'symbol']).sort_index()
        
        logger.info(f"Loaded {len(df)} records from CSV")
        return df
    
    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the loaded data.
        
        Args:
            data: Raw market data.
            
        Returns:
            Preprocessed market data.
        """
        logger.info("Preprocessing market data")
        
        preprocessing_config = self.config.preprocessing
        
        # Handle missing values
        if preprocessing_config.fill_method == "forward":
            data = data.fillna(method='ffill')
        elif preprocessing_config.fill_method == "backward":
            data = data.fillna(method='bfill')
        elif preprocessing_config.fill_method == "interpolate":
            data = data.interpolate()
        
        # Remove outliers if requested
        if preprocessing_config.remove_outliers:
            data = self._remove_outliers(data, preprocessing_config.outlier_threshold)
        
        # Calculate returns
        data = self._calculate_returns(data)
        
        logger.info("Data preprocessing completed")
        return data
    
    def _remove_outliers(self, data: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Remove outliers from the data.
        
        Args:
            data: Market data.
            threshold: Standard deviation threshold for outlier detection.
            
        Returns:
            Data with outliers removed.
        """
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col in ['open', 'high', 'low', 'close']:
                mean = data[col].mean()
                std = data[col].std()
                
                # Replace outliers with NaN
                outlier_mask = np.abs(data[col] - mean) > threshold * std
                data.loc[outlier_mask, col] = np.nan
        
        return data
    
    def _calculate_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate returns for each asset.
        
        Args:
            data: Market data with OHLCV.
            
        Returns:
            Data with returns calculated.
        """
        # Calculate daily returns
        data['returns'] = data.groupby('symbol')['close'].pct_change()
        
        # Calculate log returns
        data['log_returns'] = np.log(data['close'] / data.groupby('symbol')['close'].shift(1))
        
        # Calculate volatility (rolling 30-day)
        data['volatility'] = data.groupby('symbol')['returns'].rolling(30).std()
        
        return data


class PortfolioDataLoader(DataLoader):
    """Portfolio holdings and weights data loader."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize portfolio data loader.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
    
    def load_data(self) -> pd.DataFrame:
        """Load portfolio holdings data.
        
        Returns:
            DataFrame with portfolio holdings.
        """
        # For now, create a simple equal-weight portfolio
        # In practice, this would load from a database or file
        symbols = self.config.get('symbols', ['SPY', 'TLT', 'GLD', 'VTI', 'AGG'])
        weights = np.ones(len(symbols)) / len(symbols)
        
        portfolio_data = pd.DataFrame({
            'symbol': symbols,
            'weight': weights,
            'asset_type': ['equity', 'bond', 'commodity', 'equity', 'bond']
        })
        
        return portfolio_data
    
    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess portfolio data.
        
        Args:
            data: Raw portfolio data.
            
        Returns:
            Preprocessed portfolio data.
        """
        # Ensure weights sum to 1
        data['weight'] = data['weight'] / data['weight'].sum()
        
        return data


def load_market_data(config: DictConfig) -> pd.DataFrame:
    """Load and preprocess market data.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Preprocessed market data.
    """
    loader = MarketDataLoader(config)
    data = loader.load_data()
    return loader.preprocess_data(data)


def load_portfolio_data(config: DictConfig) -> pd.DataFrame:
    """Load and preprocess portfolio data.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Preprocessed portfolio data.
    """
    loader = PortfolioDataLoader(config)
    data = loader.load_data()
    return loader.preprocess_data(data)
