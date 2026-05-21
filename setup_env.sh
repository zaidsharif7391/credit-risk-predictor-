#!/bin/bash
# Environment Setup Script for Linux/Mac

echo "Creating virtual environment 'venv'..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing required libraries from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup complete! You can now run 'source venv/bin/activate' to use your environment."
