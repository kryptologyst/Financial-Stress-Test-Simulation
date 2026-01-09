#!/usr/bin/env python3
"""Setup script for Financial Stress Test Simulation."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🚀 Setting up Financial Stress Test Simulation")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        sys.exit(1)
    
    print(f"✅ Python version: {sys.version}")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Create necessary directories
    directories = [
        "data/raw",
        "data/processed", 
        "assets",
        "logs",
        "models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Run tests
    if not run_command("python -m pytest tests/ -v", "Running tests"):
        print("⚠️ Tests failed, but continuing setup")
    
    # Format code
    if not run_command("black src/ tests/ scripts/ demo/", "Formatting code"):
        print("⚠️ Code formatting failed, but continuing setup")
    
    # Lint code
    if not run_command("ruff check src/ tests/ scripts/ demo/", "Linting code"):
        print("⚠️ Code linting failed, but continuing setup")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the demo: streamlit run demo/streamlit_app.py")
    print("2. Run the main script: python scripts/main.py")
    print("3. Explore the notebooks: jupyter notebook notebooks/")
    print("\n⚠️ Remember: This is for research and educational purposes only!")


if __name__ == "__main__":
    main()
