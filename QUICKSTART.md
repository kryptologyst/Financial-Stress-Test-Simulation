# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd financial-stress-test-simulation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Interactive Demo

```bash
streamlit run demo/streamlit_app.py
```

Open your browser to `http://localhost:8501` and explore the interactive stress testing interface.

### 3. Run the Main Application

```bash
python scripts/main.py
```

This will run a complete stress test analysis with synthetic data and generate visualizations.

### 4. Explore the Code

- **Source Code**: `src/` - Core implementation
- **Configuration**: `configs/` - All settings and parameters
- **Examples**: `notebooks/` - Jupyter notebook examples
- **Tests**: `tests/` - Unit tests and integration tests

## 📊 What You'll See

### Interactive Demo Features:
- **Portfolio Configuration**: Set initial capital, rebalance frequency
- **Risk Parameters**: Adjust VaR confidence levels, position limits
- **Stress Scenarios**: Run market crash, rate hike, liquidity crisis tests
- **Real-time Results**: Live performance metrics and visualizations

### Main Application Output:
- **Risk Metrics**: VaR, Expected Shortfall, Sharpe ratio, drawdowns
- **Stress Test Results**: Impact analysis for different scenarios
- **Portfolio Optimization**: Efficient frontier and optimal weights
- **Visualizations**: Performance charts, risk dashboards, correlation heatmaps

## 🔧 Customization

### Modify Stress Scenarios

Edit `configs/model/stress_test.yaml`:

```yaml
stress_scenarios:
  custom_scenario:
    name: "My Custom Scenario"
    stock_shock: -0.20
    bond_shock: -0.15
    volatility_multiplier: 1.8
    correlation_increase: 0.25
```

### Change Data Source

Edit `configs/data/market_data.yaml`:

```yaml
source: "yahoo"  # or "csv", "synthetic"
yahoo:
  symbols: ["AAPL", "MSFT", "GOOGL", "TSLA"]
  start_date: "2020-01-01"
  end_date: "2024-01-01"
```

### Adjust Portfolio Settings

Edit `configs/config.yaml`:

```yaml
portfolio:
  initial_value: 500000
  rebalance_frequency: "quarterly"
  transaction_costs: 0.002
```

## 📈 Key Metrics Explained

- **VaR (Value at Risk)**: Maximum expected loss at a given confidence level
- **ES (Expected Shortfall)**: Average loss beyond VaR threshold
- **Sharpe Ratio**: Risk-adjusted return measure
- **Sortino Ratio**: Downside risk-adjusted return
- **Calmar Ratio**: Return to maximum drawdown ratio
- **Maximum Drawdown**: Largest peak-to-trough decline

## 🎯 Use Cases

### Research & Education
- Learn about portfolio risk management
- Understand stress testing methodologies
- Explore optimization techniques
- Study market behavior under stress

### Portfolio Analysis
- Assess portfolio resilience
- Compare different asset allocations
- Evaluate risk-return trade-offs
- Test investment strategies

### Risk Management
- Quantify portfolio risks
- Identify vulnerable positions
- Plan for extreme scenarios
- Monitor risk metrics over time

## ⚠️ Important Notes

- **Educational Use Only**: This is not investment advice
- **Hypothetical Results**: Backtests don't guarantee future performance
- **Data Limitations**: Results depend on data quality and assumptions
- **Professional Advice**: Consult qualified professionals for real investments

## 🆘 Troubleshooting

### Common Issues:

1. **Import Errors**: Make sure you're in the project directory and virtual environment is activated
2. **Data Loading**: Check internet connection for Yahoo Finance data
3. **Memory Issues**: Reduce `n_periods` in synthetic data configuration
4. **Plotting Errors**: Ensure matplotlib backend is properly configured

### Getting Help:

- Check the documentation in `README.md`
- Review example notebooks in `notebooks/`
- Run tests: `pytest tests/ -v`
- Check configuration files in `configs/`

## 🔄 Next Steps

1. **Explore Examples**: Run through the Jupyter notebooks
2. **Customize Scenarios**: Modify stress test parameters
3. **Add Your Data**: Import your own market data
4. **Extend Models**: Add new risk models or optimization methods
5. **Contribute**: Submit improvements and bug fixes

## 📚 Learn More

- **Documentation**: Complete API docs in `docs/`
- **Configuration**: Detailed config reference
- **Examples**: More examples in `notebooks/`
- **Tests**: See test cases for usage examples

---

**Ready to start? Run `streamlit run demo/streamlit_app.py` and begin exploring!**
