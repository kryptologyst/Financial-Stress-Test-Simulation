# Financial Stress Test Simulation

A comprehensive financial stress testing framework for portfolio risk assessment, designed for research and educational purposes.

## ⚠️ IMPORTANT DISCLAIMER

**This software is for research and educational purposes only.**

- This tool is NOT investment advice and should not be used for actual investment decisions
- Results may be inaccurate and should not be relied upon for financial decisions
- Backtests are hypothetical and past performance does not guarantee future results
- Always consult with qualified financial professionals before making investment decisions
- The authors assume no responsibility for any financial losses or decisions made based on this software

## Overview

This project provides a modern, production-ready framework for financial stress testing that includes:

- **Advanced Risk Models**: VaR, Expected Shortfall, Monte Carlo simulations
- **Portfolio Optimization**: Mean-variance, risk parity, Black-Litterman optimization
- **Comprehensive Backtesting**: Realistic transaction costs, slippage, and risk management
- **Stress Testing**: Multiple scenario analysis with customizable shocks
- **Interactive Demo**: Streamlit-based web application for exploration
- **Professional Visualization**: Publication-ready charts and dashboards

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Financial-Stress-Test-Simulation.git
cd Financial-Stress-Test-Simulation
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Demo

Launch the interactive Streamlit demo:
```bash
streamlit run demo/streamlit_app.py
```

### Running the Main Application

Execute the main stress test analysis:
```bash
python scripts/main.py
```

## 📁 Project Structure

```
financial-stress-test-simulation/
├── src/                          # Source code
│   ├── data/                     # Data loading and preprocessing
│   │   └── market_data.py        # Market data loader
│   ├── models/                    # Risk and optimization models
│   │   ├── stress_test.py        # Stress testing models
│   │   └── portfolio_optimizer.py # Portfolio optimization
│   ├── backtest/                  # Backtesting framework
│   │   └── portfolio_backtest.py  # Portfolio backtesting
│   └── utils/                     # Utilities
│       └── visualization.py       # Visualization tools
├── configs/                       # Configuration files
│   ├── config.yaml               # Main configuration
│   ├── data/                     # Data configuration
│   ├── model/                    # Model configuration
│   └── backtest/                 # Backtest configuration
├── data/                         # Data storage
│   ├── raw/                      # Raw data
│   └── processed/                # Processed data
├── scripts/                      # Executable scripts
│   └── main.py                   # Main application
├── demo/                         # Interactive demos
│   └── streamlit_app.py          # Streamlit web app
├── tests/                        # Unit tests
├── assets/                       # Generated outputs
├── notebooks/                    # Jupyter notebooks
└── docs/                        # Documentation
```

## 🔧 Configuration

The project uses Hydra for configuration management. Key configuration files:

- `configs/config.yaml`: Main configuration
- `configs/data/market_data.yaml`: Data source settings
- `configs/model/stress_test.yaml`: Stress testing parameters
- `configs/backtest/portfolio_backtest.yaml`: Backtesting settings

### Key Configuration Options

```yaml
# Portfolio settings
portfolio:
  initial_value: 100000
  rebalance_frequency: "monthly"
  transaction_costs: 0.001

# Stress test scenarios
stress_test:
  scenarios:
    - name: "market_crash"
      stock_shock: -0.30
      bond_shock: -0.10
      volatility_multiplier: 2.0
```

## Features

### Risk Metrics

- **Value at Risk (VaR)**: Historical, parametric, and Monte Carlo methods
- **Expected Shortfall (ES)**: Conditional VaR for tail risk assessment
- **Maximum Drawdown**: Peak-to-trough decline analysis
- **Performance Ratios**: Sharpe, Sortino, Calmar ratios
- **Tail Risk**: Skewness, kurtosis, and extreme value analysis

### Portfolio Optimization

- **Mean-Variance Optimization**: Classic Markowitz optimization
- **Risk Parity**: Equal risk contribution portfolios
- **Black-Litterman**: Incorporates market views and equilibrium
- **Constraints**: Position limits, turnover constraints, transaction costs

### Stress Testing

- **Scenario Analysis**: Predefined stress scenarios
- **Monte Carlo Simulation**: Statistical stress testing
- **Custom Scenarios**: User-defined shock parameters
- **Impact Analysis**: Quantified stress impact metrics

### Backtesting

- **Realistic Execution**: Transaction costs and slippage
- **Risk Management**: Stop-loss, position limits
- **Performance Attribution**: Factor decomposition
- **Rolling Analysis**: Time-varying performance metrics

## Visualization

The framework includes comprehensive visualization tools:

- **Performance Charts**: Portfolio value, returns, drawdowns
- **Risk Dashboards**: Comprehensive risk metric displays
- **Stress Test Results**: Scenario impact analysis
- **Efficient Frontier**: Risk-return optimization visualization
- **Correlation Analysis**: Asset relationship heatmaps

##  Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Usage Examples

### Basic Stress Test

```python
from src.models.stress_test import StressTestModel
from src.data.market_data import load_market_data

# Load data
market_data = load_market_data(config)

# Initialize stress test model
stress_model = StressTestModel(config.model)

# Calculate risk metrics
risk_metrics = stress_model.calculate_risk_metrics(portfolio_returns)

# Run stress tests
stress_results = stress_model.run_stress_test(portfolio_returns, weights)
```

### Portfolio Optimization

```python
from src.models.portfolio_optimizer import PortfolioOptimizer

# Initialize optimizer
optimizer = PortfolioOptimizer(config.optimization)

# Optimize portfolio
results = optimizer.optimize_portfolio(expected_returns, cov_matrix)

# Calculate efficient frontier
frontier = optimizer.calculate_efficient_frontier(expected_returns, cov_matrix)
```

### Backtesting

```python
from src.backtest.portfolio_backtest import PortfolioBacktest

# Initialize backtest
backtest = PortfolioBacktest(config.backtest)

# Run backtest
results = backtest.run_backtest(market_data, portfolio_weights)
```

## Data Sources

The framework supports multiple data sources:

- **Synthetic Data**: Generated for testing and demonstration
- **Yahoo Finance**: Real market data via yfinance
- **CSV Files**: Custom data import
- **Database**: Extensible for custom data sources

### Data Schema

Market data should include:
- `date`: Timestamp
- `symbol`: Asset identifier
- `open`, `high`, `low`, `close`: OHLC prices
- `volume`: Trading volume
- `returns`: Calculated returns

## 🛠️ Development

### Code Quality

The project enforces code quality through:

- **Type Hints**: Full type annotation coverage
- **Documentation**: Google/NumPy style docstrings
- **Formatting**: Black code formatting
- **Linting**: Ruff for code quality
- **Testing**: Comprehensive unit test coverage

### Pre-commit Hooks

Install pre-commit hooks:

```bash
pre-commit install
```

### Adding New Features

1. Create feature branch
2. Implement with tests
3. Update documentation
4. Submit pull request

## Documentation

- **API Documentation**: Available in `docs/api/`
- **User Guide**: Comprehensive usage examples
- **Developer Guide**: Contributing guidelines
- **Configuration Reference**: Complete config documentation

## Contributing

Contributions are welcome! Please see `CONTRIBUTING.md` for guidelines.

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Install development dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```
4. Make changes with tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see `LICENSE` file for details.

## Acknowledgments

- Financial risk management community
- Open source financial libraries
- Academic research in portfolio optimization
- Risk management practitioners

## Support

For questions and support:

- Create an issue on GitHub
- Check the documentation
- Review existing issues and discussions

## Changelog

See `CHANGELOG.md` for version history and updates.

---

**Remember**: This software is for research and educational purposes only. Not investment advice.
# Financial-Stress-Test-Simulation
