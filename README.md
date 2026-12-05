# 🌾 AI-Based Agricultural Market Price Prediction and Smart Selling Recommendation System

An AI-powered web application that predicts agricultural crop prices using Machine Learning and provides farmers with estimated market prices to support better selling decisions.

## 📌 Project Overview

Agricultural prices fluctuate due to several factors, including crop type, location, season, market conditions, demand, and supply.

This project uses a **Random Forest Regression model** to estimate agricultural crop prices based on historical and generated agricultural data.

The application provides a web-based dashboard, price prediction interface, REST APIs, and a Supabase database.

## 🎯 Objectives

- Predict agricultural crop prices using Machine Learning.
- Provide price estimates for different crops and states.
- Retrieve available markets and seasons from the database.
- Provide an interactive web interface.
- Store agricultural records using Supabase.
- Support informed agricultural selling decisions.

## 🚀 Features

- Agricultural price prediction.
- Multiple crop and state selection.
- Market and season selection.
- Prediction for a selected number of future days.
- Interactive dashboard.
- REST API integration.
- Supabase database connectivity.
- Model evaluation metrics.

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| ML Algorithm | Random Forest Regression |
| Data Processing | Pandas, NumPy |
| Backend | Flask |
| Frontend | HTML, CSS |
| Database | Supabase |
| Model Storage | Joblib |
| API Testing | Browser Developer Tools |

## 🧠 Machine Learning Model

**Algorithm:** Random Forest Regressor

The model uses agricultural features such as:

- Crop name
- State
- District
- Market name
- Season
- Previous price
- Demand index
- Supply index
- Weather-related features

### Model Evaluation

| Metric | Result |
|---|---:|
| MAE | ₹849 |
| RMSE | ₹1,362 |
| R² Score | 0.9173 |

These are results from the project's experimental evaluation. The dataset is synthetically generated, so these metrics do not establish real-world market forecasting accuracy.

## 🗄️ Database

The project uses **Supabase (PostgreSQL)** to store agricultural price records.

Database table:

`agricultural_prices`

The table contains information such as:

- Record ID
- Date
- Crop name
- State and district
- Market name
- Minimum, maximum and modal prices
- Arrivals
- Temperature
- Rainfall
- Humidity
- Season
- Previous price
- Demand and supply indices

## 🔗 REST API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks application and database status |
| `/api/options` | GET | Retrieves available crops, states and seasons |
| `/api/markets` | GET | Retrieves markets for a selected state |
| `/api/predict` | POST | Generates a crop price prediction |

### Example Prediction Request

```json
{
  "crop": "Rice",
  "state": "Tamil Nadu",
  "market": "Tamil Nadu Central Market",
  "season": "Summer",
  "days": 7
}
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/agricultural-price-prediction.git
```

### 2. Open the project folder

```bash
cd agricultural-price-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_secret_key
```

Use your own Supabase credentials. Never upload the `.env` file to GitHub.

### 7. Run the application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000/
```

## 🧪 API Testing

The REST APIs were tested using browser Developer Tools.

The following endpoints returned successful HTTP 200 responses:

- Health API
- Options API
- Markets API
- Price Prediction API

## 📊 Dataset Information

The project uses a locally generated synthetic agricultural dataset containing approximately 1,000,000 records across multiple crops, states, markets, and dates.

A subset of records is stored in Supabase for application use.

**Note:** The dataset is synthetically generated for academic and experimental purposes. Predictions should not be treated as actual market prices or financial guarantees.

## 🔮 Future Enhancements

- Integration with verified real-world agricultural market data.
- Improved model performance using real historical datasets.
- Interactive price trend visualizations.
- Additional crop recommendations.
- Deployment to a cloud hosting platform.

## 👨‍💻 Project Information

**Project Title:** AI-Based Agricultural Market Price Prediction and Smart Selling Recommendation System

**Domain:** Artificial Intelligence and Machine Learning

**Application Type:** Full-Stack Web Application

**Purpose:** Academic Project / Open Innovation

## 📜 License

This project is developed for educational and academic purposes.
