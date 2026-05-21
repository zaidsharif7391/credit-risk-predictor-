# Credit Risk Assessment and Default Prediction Project (Indian Banking Edition)

This project explores credit risk assessment and loan default prediction using a large-scale dataset modeled after the **Indian Bank & CIBIL** real-world schema.

## New Features
- **Large-Scale Analysis**: Model trained on 50,000+ records for high accuracy.
- **Indian Banking Context**: Uses real features like `Total_TL`, `CC_utilization`, `NETMONTHLYINCOME`, and `Credit_Score` (CIBIL).
- **Clustering Comparison**: Compares K-Means and Hierarchical Clustering for best customer segmentation.
- **Flask Web Interface**: Upload CSV files for real-time risk predictions.
- **Dedicated Environment Setup**: Scripts for Windows and Linux/Mac for easy local setup.

## Project Structure
- `analysis_pipeline.py`: Main script for large-scale data analysis and model training.
- `app.py`: Flask web application for predicting risk categories.
- `models/`: Saved models (`rf_model.pkl`, `scaler.pkl`) for use in the web app.
- `visualizations/`: Plots showing risk distribution and feature importance.
- `templates/`: HTML templates for the web interface.
- `requirements.txt`: List of Python dependencies.
- **`setup_env.sh` / `setup_env.bat`**: Scripts to automatically create your environment.
- `MODEL_LOGIC.md`: Technical breakdown of the analytical framework.

## How to Set Up
### 1. Run the Setup Script
- **Windows**: Double-click `setup_env.bat` or run `.\setup_env.bat`in  your terminal.
- **Linux/Mac**: Run `chmod +x setup_env.sh && ./setup_env.sh` in your terminal.

This will automatically create a virtual environment (`venv`) and install all required libraries.

### 2. Activate the Environment
- **Windows**: `venv\Scripts\activate`
- **Linux/Mac**: `source venv/bin/activate`

## How to Run
1. **Run Analysis**:
   ```bash
   python analysis_pipeline.py
   ```
2. **Run Web App**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser to start predicting!

## Author
Mohd Zaid Sharif
