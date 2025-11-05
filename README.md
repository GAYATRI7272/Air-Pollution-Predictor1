# 🌍 Air Pollution Predictor

A machine learning-based web application to predict Air Quality Index (AQI) based on environmental and urban factors.

## Features

- 🎯 **Real-time Predictions**: Predict AQI values based on input parameters
- 🤖 **Machine Learning Model**: Uses Random Forest Regressor for accurate predictions
- 📊 **Interactive Dashboard**: User-friendly Streamlit interface
- 🔍 **Feature Importance**: Visualize which factors most affect pollution levels
- 📈 **AQI Categories**: Get color-coded air quality categories (Good, Moderate, Unhealthy, etc.)

## Input Parameters

The model considers the following factors:

- **Temperature** (°C): Ambient temperature
- **Humidity** (%): Relative humidity
- **Wind Speed** (km/h): Wind velocity
- **Traffic Density** (0-100): Level of vehicle traffic
- **Industrial Activity** (0-10): Level of industrial emissions
- **Time of Day** (Hour): Hour of the day (0-23)
- **Day of Week**: Day of the week

## AQI Categories

- 🟢 **Good (0-50)**: Air quality is satisfactory
- 🟡 **Moderate (51-100)**: Acceptable for most people
- 🟠 **Unhealthy for Sensitive Groups (101-150)**: May affect sensitive individuals
- 🔴 **Unhealthy (151-200)**: Everyone may experience health effects
- 🟣 **Very Unhealthy (201-300)**: Health alert
- ⚫ **Hazardous (301-500)**: Health warning of emergency conditions

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Web Interface (Streamlit)

1. **Run the Streamlit app**:
   ```bash
   streamlit run pollution_predictor.py
   ```

2. **Train the model**:
   - Click "🔄 Train Model" in the sidebar
   - Wait for training to complete

3. **Make predictions**:
   - Adjust the input sliders
   - Select the day of the week
   - Click "🔮 Predict Pollution"
   - View the predicted AQI and air quality category

### Option 2: Command Line Interface

1. **Run the Python script**:
   ```bash
   python pollution_predictor_cli.py
   ```

2. **Follow the prompts**:
   - Enter values for each parameter when prompted
   - Press Enter to use default values
   - View the prediction results in the terminal

## Model Details

- **Algorithm**: Random Forest Regressor
- **Training Data**: 1000 synthetic samples
- **Features**: 7 input features
- **Metrics**: Mean Absolute Error (MAE) and R² Score

## Notes

- The model uses synthetic data for demonstration purposes
- For production use, train the model with real pollution data
- The model is retrained each time you click "Train Model"

## Requirements

- Python 3.8+
- Streamlit
- Pandas
- NumPy
- scikit-learn

## License

This project is open source and available for educational purposes.

