import os
import requests
import pandas as pd
import sqlite3
from datetime import datetime, timedelta
from mcp.server import MCPServer
from dotenv import load_dotenv

load_dotenv()
mcp = MCPServer("WeatherFDE")
DB_FILE = "weather_history.db"


# ==========================================
# 1. DATABASE SETUP (SQLite)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS weather_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            city TEXT,
            date TEXT,
            temperature REAL,
            rain_probability REAL
        )
    ''')
    conn.commit()
    conn.close()


init_db()


@mcp.tool()
def save_weather_to_db(city: str, date: str, temp: float, rain: float) -> str:
    """Saves a weather reading to the local SQLite database."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO weather_logs (city, date, temperature, rain_probability) VALUES (?, ?, ?, ?)",
            (city, date, temp, rain)
        )
        conn.commit()
        conn.close()
        return "Saved to database."
    except Exception as e:
        return f"DB Error: {str(e)}"


# ==========================================
# 2. MCP TOOLS (ACTIONS & DATA FETCHING)
# ==========================================

@mcp.tool()
def get_city_coordinates(city_name: str) -> str:
    """Fetches the latitude and longitude for a given city name."""
    url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1&language=en&format=json"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if not data.get('results'):
            return f"Error: Could not find coordinates for '{city_name}'."
        result = data['results'][0]
        return f"Found {result['name']}. Latitude: {result['latitude']}, Longitude: {result['longitude']}"
    except Exception as e:
        return f"Error fetching coordinates: {str(e)}"


@mcp.tool()
def get_weather_forecast(latitude: float, longitude: float) -> str:
    """Fetches current weather and 7-day forecast."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}"
        f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,wind_direction_10m"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&timezone=auto"
    )
    try:
        data = requests.get(url).json()
        current = data.get('current', {})
        daily = data.get('daily', {})

        if 'time' in daily and len(daily['time']) > 0:
            save_weather_to_db("Unknown", daily['time'][0], daily['temperature_2m_max'][0],
                               daily['precipitation_probability_max'][0])

        df = pd.DataFrame({
            'Date': daily['time'], 'Max Temp': daily['temperature_2m_max'],
            'Min Temp': daily['temperature_2m_min'], 'Rain Prob': daily['precipitation_probability_max']
        })
        return f"Current: {current.get('temperature_2m')}C, Feels Like: {current.get('apparent_temperature')}C.\n\n{df.to_string(index=False)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
def get_ml_3day_forecast(latitude: float, longitude: float) -> str:
    """Trains an ARIMA time-series model on 30 days of history to predict the next 3 days."""
    try:
        from statsmodels.tsa.arima.model import ARIMA
        import warnings
        warnings.filterwarnings("ignore")

        end_date = (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=32)).strftime('%Y-%m-%d')
        url = f"https://archive-api.open-meteo.com/v1/archive?latitude={latitude}&longitude={longitude}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max&timezone=auto"

        temps = requests.get(url).json()['daily']['temperature_2m_max']
        if len(temps) < 10: return "Not enough data for ML."

        model = ARIMA(temps, order=(2, 1, 1))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=3)

        return f"ARIMA 3-Day Forecast: Day 1: {round(forecast[0], 1)}°C, Day 2: {round(forecast[1], 1)}°C, Day 3: {round(forecast[2], 1)}°C."
    except Exception as e:
        return f"ARIMA Error: {str(e)}"


# ==========================================
# 3. ADVANCED MCP: RESOURCES & PROMPTS
# ==========================================

@mcp.resource("weather://nigeria_cities")
def get_nigeria_cities_resource() -> str:
    """Exposes the list of the 32 major Nigerian cities as a readable resource."""
    cities = [
        "Umuahia", "Yola", "Uyo", "Bauchi", "Yenagoa", "Makurdi", "Maiduguri", "Calabar",
        "Abakaliki", "Benin City", "Enugu", "Gombe", "Owerri", "Dutse", "Kaduna", "Kano",
        "Lokoja", "Ilorin", "Ikeja", "Lafia", "Minna", "Abeokuta", "Akure", "Oshogbo",
        "Ibadan", "Jos", "Port Harcourt", "Sokoto", "Jalingo", "Gusau", "Abuja", "Ogbomoso"
    ]
    return "Major Nigerian Cities:\n- " + "\n- ".join(cities)


@mcp.resource("weather://alerts")
def get_severe_weather_alerts() -> str:
    """Reads the SQLite DB and flags any extreme weather conditions."""
    try:
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query("SELECT * FROM weather_logs ORDER BY id DESC LIMIT 200", conn)
        conn.close()

        if df.empty: return "No alerts."

        alerts = []
        for _, row in df.iterrows():
            if row['temperature'] > 38:
                alerts.append(f"🚨 Extreme Heat in {row['city']} ({row['temperature']}°C)")
            if row['rain_probability'] > 80:
                alerts.append(f"🌧️ Flood Risk in {row['city']} ({row['rain_probability']}%)")

        if alerts:
            return "\n".join(list(set(alerts)))  # Remove duplicates
        return "No severe weather alerts at this time."
    except:
        return "No alerts data available."


@mcp.prompt()
def packing_list_prompt(city: str) -> str:
    """Provides a reusable prompt template for generating a packing list."""
    return (
        f"You are an expert travel assistant. Based on the 7-day weather forecast for {city}, "
        "generate a highly specific packing list. Mention what clothes to wear, if an umbrella or "
        "sunscreen is needed, and any other travel essentials. Use a bulleted list."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")