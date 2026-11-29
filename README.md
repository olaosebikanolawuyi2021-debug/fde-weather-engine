# ⛅️ AI Weather Intelligence Engine

An advanced Forward Deployed Engineering (FDE) application that provides real-time weather metrics, 7-day forecasting, Machine Learning predictions, and a conversational AI assistant.

## 🚀 Features
* **Live Metrics:** Current temperature, humidity, wind speed/direction, and "feels like" temperature.
* **Visualizations:** Interactive Altair charts comparing up to two cities.
* **Machine Learning:** Fetches historical data to train a predictive model for tomorrow's temperature.
* **Weather Alerts:** Automatic detection of extreme heat, high winds, and heavy rain.
* **Conversational AI:** Powered by Anthropic Claude and Model Context Protocol (MCP) for natural language weather queries.

## 🛠️ Tech Stack
* Python 3.10+
* Streamlit (UI)
* Anthropic API (Claude 3.5 Sonnet)
* Model Context Protocol (MCP)
* Open-Meteo API (Weather Data)
* Scikit-Learn (Machine Learning)

## 🏃‍♂️ How to Run
1. Clone the repository.
2. Install dependencies: `uv sync` (or `pip install -r requirements.txt`)
3. Add your Anthropic API key to a `.env` file.
4. Run the app: `uv run streamlit run app.py`