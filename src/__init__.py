"""Financial Stress Test Simulation - Main Package."""

__version__ = "1.0.0"
__author__ = "Financial AI Research Team"
__description__ = "Comprehensive financial stress testing framework for portfolio risk assessment"

from . import data
from . import models
from . import backtest
from . import utils

__all__ = [
    'data',
    'models', 
    'backtest',
    'utils'
]
