from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Load models
try:
    rf_model = joblib.load('models/rf_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    le_target = joblib.load('models/le_target.pkl')
except Exception as e:
    print(f"Error loading models: {e}")

# Features used in the model
FEATURES = ['Age', 'NetMonthlyIncome', 'Credit_Score', 'Total_TL', 'Tot_Missed_Pmnt', 'CC_utilization', 'Time_With_Curr_Empr']

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file part"
    file = request.files['file']
    if file.filename == '':
        return "No selected file"
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and process CSV
        df = pd.read_csv(filepath)
        
        # Check for missing features
        missing_features = [f for f in FEATURES if f not in df.columns]
        if missing_features:
            return f"Missing features in CSV: {', '.join(missing_features)}"
        
        # Scale and predict
        X_scaled = scaler.transform(df[FEATURES])
        preds = rf_model.predict(X_scaled)
        df['Predicted_Risk_Category'] = le_target.inverse_transform(preds)
        
        # Save results
        results_path = os.path.join(app.config['UPLOAD_FOLDER'], 'results_' + filename)
        df.to_csv(results_path, index=False)
        
        return render_template('results.html', tables=[df.to_html(classes='data', header="true")], 
                               filename='results_' + filename)
    
    return "Invalid file type"

@app.route('/download/<filename>')
def download(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename), as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
