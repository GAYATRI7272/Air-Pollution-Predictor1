"""
Air Pollution Predictor - Command Line Version
Predicts Air Quality Index (AQI) based on environmental and urban factors.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import datetime
import requests


def generate_sample_data(n_samples=1000):
    """Generate synthetic pollution data for training"""
    np.random.seed(42)
    
    data = {
        'temperature': np.random.normal(25, 5, n_samples),
        'humidity': np.random.normal(60, 15, n_samples),
        'wind_speed': np.random.normal(15, 5, n_samples),
        'traffic_density': np.random.uniform(0, 100, n_samples),
        'industrial_activity': np.random.uniform(0, 10, n_samples),
        'time_of_day': np.random.uniform(0, 24, n_samples),
        'day_of_week': np.random.randint(0, 7, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create AQI based on multiple factors (realistic formula)
    df['aqi'] = (
        50 + 
        2 * df['traffic_density'] +
        3 * df['industrial_activity'] +
        0.5 * abs(df['temperature'] - 25) +
        0.3 * (100 - df['humidity']) +
        -0.4 * df['wind_speed'] +
        2 * np.sin(df['time_of_day'] * np.pi / 12) +  # Peak hours
        np.random.normal(0, 10, n_samples)  # Random noise
    )
    
    # Ensure AQI is within reasonable bounds (0-500)
    df['aqi'] = np.clip(df['aqi'], 0, 500)
    df['aqi'] = df['aqi'].round(0).astype(int)
    
    return df


def train_model(df):
    """Train a Random Forest model for pollution prediction"""
    feature_cols = ['temperature', 'humidity', 'wind_speed', 'traffic_density', 
                   'industrial_activity', 'time_of_day', 'day_of_week']
    X = df[feature_cols]
    y = df['aqi']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, mae, r2, feature_cols


def get_aqi_category(aqi):
    """Get AQI category and description"""
    if aqi <= 50:
        return "Good", "🟢"
    elif aqi <= 100:
        return "Moderate", "🟡"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "🟠"
    elif aqi <= 200:
        return "Unhealthy", "🔴"
    elif aqi <= 300:
        return "Very Unhealthy", "🟣"
    else:
        return "Hazardous", "⚫"


def fetch_weather_inputs(lat: float, lon: float):
    """Fetch current environmental inputs from Open-Meteo weather API.

    Returns a dict with temperature (°C), humidity (%), wind_speed (km/h),
    time_of_day (0-23 float), day_of_week (0=Mon..6=Sun).
    """
    base = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
        ]),
        "timezone": "UTC",
        "past_days": 1,
    }
    resp = requests.get(base, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        raise ValueError("No weather data returned")

    # Pick the last available hour as 'current'
    idx = -1
    temperature = float(hourly["temperature_2m"][idx])
    humidity = float(hourly["relative_humidity_2m"][idx])
    wind_speed = float(hourly["wind_speed_10m"][idx])

    now_utc = datetime.utcnow()
    time_of_day = float(now_utc.hour)
    day_of_week = int(now_utc.weekday())  # 0=Mon..6=Sun

    return {
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "time_of_day": time_of_day,
        "day_of_week": day_of_week,
    }


def predict_pollution(model, temperature, humidity, wind_speed, traffic_density, 
                     industrial_activity, time_of_day, day_of_week):
    """Make a pollution prediction"""
    input_data = pd.DataFrame({
        'temperature': [temperature],
        'humidity': [humidity],
        'wind_speed': [wind_speed],
        'traffic_density': [traffic_density],
        'industrial_activity': [industrial_activity],
        'time_of_day': [time_of_day],
        'day_of_week': [day_of_week]
    })
    
    prediction = model.predict(input_data)[0]
    prediction = max(0, min(500, round(prediction)))
    
    return prediction


def main():
    """Main function to run the pollution predictor"""
    print("=" * 60)
    print("🌍 Air Pollution Predictor - Python CLI Version")
    print("=" * 60)
    
    # Generate and train model
    print("\n📊 Generating training data...")
    df = generate_sample_data(1000)
    
    print("🤖 Training Random Forest model...")
    model, mae, r2, feature_cols = train_model(df)
    print(f"✅ Model trained successfully!")
    print(f"   Mean Absolute Error: {mae:.2f}")
    print(f"   R² Score: {r2:.3f}")
    
    # Get user input
    print("\n" + "=" * 60)
    print("📝 Enter prediction parameters:")
    print("=" * 60)
    
    try:
        use_auto = (input("Use auto weather fetch by lat/lon? (Y/n) [Y]: ") or "Y").strip().lower()
        if use_auto in ("y", "yes"):
            print("\n🌐 Auto fetch selected (Open-Meteo)")
            lat = float(input("Latitude [default: 28.6139]: ") or "28.6139")
            lon = float(input("Longitude [default: 77.2090]: ") or "77.2090")
            try:
                env = fetch_weather_inputs(lat, lon)
                print(f"   Temperature: {env['temperature']:.1f}°C | Humidity: {env['humidity']:.0f}% | Wind: {env['wind_speed']:.1f} km/h")
            except Exception as e:
                print(f"❌ Auto fetch failed: {e}. Falling back to manual defaults.")
                env = {
                    "temperature": 25.0,
                    "humidity": 60.0,
                    "wind_speed": 15.0,
                    "time_of_day": 12.0,
                    "day_of_week": 0,
                }

            traffic_density = float(input("Traffic Density (0-100) [default: 50.0]: ") or "50.0")
            industrial_activity = float(input("Industrial Activity (0-10) [default: 5.0]: ") or "5.0")

            temperature = float(env["temperature"])
            humidity = float(env["humidity"])
            wind_speed = float(env["wind_speed"])
            time_of_day = float(env["time_of_day"])
            day_of_week = int(env["day_of_week"])
        else:
            temperature = float(input("Temperature (°C) [default: 25.0]: ") or "25.0")
            humidity = float(input("Humidity (%) [default: 60.0]: ") or "60.0")
            wind_speed = float(input("Wind Speed (km/h) [default: 15.0]: ") or "15.0")
            traffic_density = float(input("Traffic Density (0-100) [default: 50.0]: ") or "50.0")
            industrial_activity = float(input("Industrial Activity (0-10) [default: 5.0]: ") or "5.0")
            time_of_day = float(input("Time of Day (Hour 0-23) [default: 12.0]: ") or "12.0")
            
            day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            print("\nDay of Week:")
            for i, day in enumerate(day_names):
                print(f"  {i}: {day}")
            day_input = input("Select day (0-6) [default: 0]: ") or "0"
            day_of_week = int(day_input)
        
        # Make prediction
        print("\n" + "=" * 60)
        print("🔮 Making prediction...")
        print("=" * 60)
        
        aqi = predict_pollution(model, temperature, humidity, wind_speed, 
                               traffic_density, industrial_activity, 
                               time_of_day, day_of_week)
        
        category, emoji = get_aqi_category(aqi)
        
        print(f"\n📈 Prediction Results:")
        print(f"   Predicted AQI: {aqi:.0f}")
        print(f"   Air Quality: {emoji} {category}")
        print(f"   Risk Level: {'Low' if aqi <= 100 else 'Moderate' if aqi <= 150 else 'High'}")
        
        # Feature importance
        print("\n🔍 Top Feature Importances:")
        importances = model.feature_importances_
        feature_importance = list(zip(feature_cols, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        for feature, importance in feature_importance:
            bar = "█" * int(importance * 50)
            print(f"   {feature:20s} {importance:.3f} {bar}")
        
        print("\n" + "=" * 60)
        
    except ValueError as e:
        print(f"\n❌ Error: Invalid input - {e}")
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")


if __name__ == "__main__":
    main()


