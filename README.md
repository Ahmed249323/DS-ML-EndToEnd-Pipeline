# 🎓 End-to-End Data Science Project

<div align="center">

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/Ahmed249323/End-To-End-Data-Science-Project/graphs/commit-activity)

**A production-ready machine learning pipeline with automated training, evaluation, and web deployment**

[Features](#features) • [Quick Start](#quick-start) • [Documentation](#usage) • [Demo](#screenshots)

</div>

---

- [🎯 Overview](#overview)
- [📁 Project Structure](#project-structure)
- [✨ Features](#features)
- [🛠 Technologies Used](#technologies-used)
- [🚀 Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Steps](#steps)
- [💻 Usage](#usage)
  - [Training the Model](#training-the-model)
  - [Running the Web Application](#running-the-web-application)
  - [Making Predictions](#making-predictions)
- [🔄 Project Pipeline](#project-pipeline)
  - [1. Data Ingestion](#1-data-ingestion)
  - [2. Data Transformation](#2-data-transformation)
  - [3. Model Training](#3-model-training)
  - [4. Model Evaluation](#4-model-evaluation)
  - [5. Prediction Pipeline](#5-prediction-pipeline)
- [📊 Model Performance](#model-performance)
- [🌐 Web Application](#web-application)
- [🤝 Contributing](#-contributing)
- [📝 License](#-license)
- [📧 Contact](#-contact)
- [🙏 Acknowledgments](#-acknowledgments)
- [📚 Additional Resources](#-additional-resources)
- [🔮 Future Enhancements](#-future-enhancements)
## Overview

This project showcases a **complete machine learning pipeline** built with industry best practices, from initial data exploration to production deployment. Perfect for understanding end-to-end ML workflows and building real-world applications.

### 🎪 What This Project Does

- 📊 **Analyzes data** through comprehensive exploratory data analysis
- 🔧 **Preprocesses features** with automated transformation pipelines
- 🤖 **Trains 8 ML models** and selects the best performer (Ridge Regression achieved 88% R²)
- 🌐 **Deploys via Flask** with an intuitive web interface
- 📝 **Logs everything** for debugging and monitoring
- 🛡️ **Handles errors gracefully** with custom exception management

### 💡 Why This Project Matters

- **Modular & Scalable**: Clean architecture that's easy to extend
- **Production-Ready**: Includes logging, error handling, and validation
- **Educational**: Learn ML engineering best practices
- **Deployment-Focused**: Not just notebooks—real deployable code

## Quick Start

Get up and running in under 5 minutes:

```bash
# 1️⃣ Clone the repository
git clone https://github.com/Ahmed249323/End-To-End-Data-Science-Project.git
cd End-To-End-Data-Science-Project

# 2️⃣ Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3️⃣ Install dependencies
pip install -r requirements.txt

# 4️⃣ Train the model (optional - pre-trained model included)
python src/pipeline/train_pipeline.py

# 5️⃣ Launch the web app
python app.py
```

🎉 **That's it!** Visit `http://localhost:5000` and start making predictions.


## Project Structure

```
End-To-End-Data-Science-Project/
│
├── artifacts/                  # Stored models and processed data
│   ├── model.pkl
│   ├── preprocessor.pkl
│   └── data/
│
├── notebook/                   # Jupyter notebooks for EDA and experiments
│   ├── EDA.ipynb
│   └── Model_Training.ipynb
│
├── src/                        # Source code
│   ├── components/            # Core components
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/              # Training and prediction pipelines
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   ├── exception.py           # Custom exception handling
│   ├── logger.py              # Logging configuration
│   └── utils.py               # Utility functions
│
├── templates/                  # HTML templates for Flask app
│   ├── index.html
│   └── home.html
│
├── catboost_info/             # CatBoost model information
├── .vscode/                   # VS Code configuration
├── app.py                     # Flask application
├── requirements.txt           # Project dependencies
├── setup.py                   # Package setup configuration
├── .gitignore                # Git ignore file
└── README.md                 # Project documentation
```

## Features

### 🏗️ Architecture
- **Modular Design**: Separated components for data ingestion, transformation, and training
- **Pipeline Automation**: End-to-end workflow from raw data to predictions
- **Configuration Management**: Centralized settings for easy customization

### 🔍 Machine Learning
- **8 ML Algorithms**: Linear, Ridge, Lasso, KNN, Decision Tree, Random Forest, XGBoost, CatBoost
- **Automated Model Selection**: Best model chosen based on test performance
- **Cross-Validation**: Robust evaluation with K-fold validation
- **Hyperparameter Tuning**: Grid search for optimal parameters

### 🛠️ Engineering
- **Comprehensive Logging**: Track every step of the pipeline
- **Custom Exception Handling**: Robust error management throughout
- **Data Validation**: Input validation and quality checks
- **Preprocessing Pipeline**: Automated feature scaling and encoding

### 🌐 Deployment
- **Flask Web App**: User-friendly interface for predictions
- **REST API**: Clean endpoints for integration
- **Responsive Design**: Works on all devices
- **Model Persistence**: Trained models saved for reuse

## Technologies Used

### Programming & Frameworks
- **Python 3.8+**
- **Flask** - Web framework
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms
- **XGBoost** - Gradient boosting
- **CatBoost** - Gradient boosting on decision trees

### Data Visualization
- **Matplotlib**
- **Seaborn**

### Development Tools
- **Jupyter Notebook** - Interactive development
- **Git** - Version control

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/Ahmed249323/End-To-End-Data-Science-Project.git
cd End-To-End-Data-Science-Project
```

2. **Create a virtual environment** (recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install the package in development mode**
```bash
pip install -e .
```

## Usage

### Training the Model

Run the training pipeline to train and save the model:

```bash
python src/components/model_trainer.py
```

This will:
- Ingest the data
- Perform data transformation
- Train multiple models
- Select the best performing model
- Save the model and preprocessor in the `artifacts/` directory

### Running the Web Application

Start the Flask application:

```bash
python app.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

### Making Predictions

You can make predictions in two ways:

1. **Via Web Interface**: Enter feature values in the web form
2. **Via Python Code**:
```python
from src.pipeline.predict_pipeline import PredictPipeline, CustomData

# Create custom data instance
data = CustomData(
    feature1=value1,
    feature2=value2,
    # ... other features
)

# Get prediction
predict_pipeline = PredictPipeline()
prediction = predict_pipeline.predict(data.get_data_as_dataframe())
print(f"Prediction: {prediction}")
```

## Project Pipeline

### 1. Data Ingestion
- Reads raw data from source
- Splits data into training and testing sets
- Saves the datasets for further processing

### 2. Data Transformation
- Handles missing values
- Encodes categorical features
- Scales numerical features
- Creates preprocessing pipeline
- Saves the preprocessor for inference

### 3. Model Training
- Trains multiple ML algorithms
- Performs hyperparameter tuning
- Evaluates models using cross-validation
- Selects the best model based on metrics
- Saves the best model

### 4. Model Evaluation
- Calculates performance metrics (R², RMSE, MAE)
- Generates comparison reports
- Validates on test set

### 5. Prediction Pipeline
- Loads trained model and preprocessor
- Processes new input data
- Generates predictions
- Returns results

## Model Performance

The project evaluates multiple models and selects the best performer based on test set performance. Key metrics include:

- **R² Score**: Coefficient of determination (higher is better, max = 1.0)
- **RMSE**: Root Mean Squared Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)

### Test Set Performance Comparison

| Model | R² Score | RMSE | MAE | Training R² |
|-------|----------|------|-----|-------------|
| **Ridge** ⭐ | **0.8806** | **5.3904** | **4.2111** | 0.8743 |
| **Linear Regression** | **0.8804** | **5.3940** | **4.2148** | 0.8743 |
| **CatBoost** | 0.8516 | 6.0086 | 4.6125 | 0.9589 |
| **Random Forest** | 0.8487 | 6.0673 | 4.7009 | 0.9774 |
| **XGBoost** | 0.8278 | 6.4733 | 5.0577 | 0.9955 |
| **Lasso** | 0.8253 | 6.5197 | 5.1579 | 0.8071 |
| **K-Neighbors** | 0.7838 | 7.2530 | 5.6210 | 0.8555 |
| **Decision Tree** | 0.7323 | 8.0709 | 6.3900 | 0.9997 |

### 🏆 Best Model: Ridge Regression

The **Ridge Regression** model achieved the best performance on the test set with:
- **R² Score**: 0.8806 (explains 88.06% of variance)
- **RMSE**: 5.3904
- **MAE**: 4.2111

**Key Observations:**
- Ridge and Linear Regression showed the best generalization with minimal overfitting
- Decision Tree and XGBoost showed signs of overfitting (high training R², lower test R²)
- CatBoost and Random Forest provided good balance between complexity and performance
- Ridge regularization slightly improved over basic Linear Regression

## Web Application

The Flask web application provides:
- **Homepage**: Input form for feature values
- **Prediction Page**: Displays prediction results
- **Responsive Design**: Works on desktop and mobile devices
- **Input Validation**: Ensures data quality

### API Endpoints

- `GET /` or `GET /home` - Home page with input form
- `POST /predictdata` - Returns prediction based on input data

## Screenshots

### Index Page
![Home Page](image.png)

### Home Page
![Results Page](image_copy.png)




### 📚 Debug Mode

Enable detailed logging to diagnose issues:

```python
# In app.py, set debug=True
app.run(debug=True, host='0.0.0.0', port=5000)

# Check logs in: logs/
```



## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

**Ahmed** - [@Ahmed249323](https://github.com/Ahmed249323)

Project Link: [https://github.com/Ahmed249323/End-To-End-Data-Science-Project](https://github.com/Ahmed249323/End-To-End-Data-Science-Project)


