import streamlit as st
import asyncio
import os
import sys  # NEW: Required for cloud deployment
import pandas as pd
import sqlite3
import altair as alt
import plotly.express as px
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from anthropic import Anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import requests

load_dotenv()

# ==========================================
# 1. CLEAN UI STYLING
# ==========================================
st.set_page_config(page_title="FDE Weather Intelligence", page_icon="🌍", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #f8f9fa; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 700; }
    .title-gradient {
        background: -webkit-linear-gradient(45deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.5rem; font-weight: 800; margin-bottom: 0px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title-gradient">🌍 Geospatial Weather Intelligence</p>', unsafe_allow_html=True)
st.markdown("Powered by Open-Meteo, Streamlit, Scikit-Learn, and Anthropic Claude.")


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def degrees_to_compass(deg):
    if deg is None: return "N/A"
    val = int((deg / 22.5) + 0.5)
    arr = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return arr[(val % 16)]


async def call_mcp_tool(tool_name, args):
    # Using sys.executable for cloud compatibility
    server_params = StdioServerParameters(command=sys.executable, args=["server.py"], env=os.environ.copy())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, args)
            return result.content[0].text if result.content else str(result)


async def get_mcp_resource(uri):
    server_params = StdioServerParameters(command=sys.executable, args=["server.py"], env=os.environ.copy())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.read_resource(uri)
            return res.contents[0].text


async def get_mcp_prompt(prompt_name, args):
    server_params = StdioServerParameters(command=sys.executable, args=["server.py"], env=os.environ.copy())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            prompt = await session.get_prompt(prompt_name, arguments=args)
            return prompt.messages[0].content.text


async def run_weather_agent(chat_history, city_context):
    server_params = StdioServerParameters(command=sys.executable, args=["server.py"], env=os.environ.copy())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = await session.list_tools()
            anthropic_tools = [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in
                               mcp_tools.tools]

            client = Anthropic()
            system_prompt_blocks = [
                {
                    "type": "text",
                    "text": f"You are an expert weather assistant. The user is currently looking at: {city_context}. Use your tools to fetch live data if needed. Keep answers short and conversational.",
                    "cache_control": {"type": "ephemeral"}
                }
            ]

            response = client.messages.create(
                model="claude-sonnet-4-6", max_tokens=4000,
                system=system_prompt_blocks, messages=chat_history, tools=anthropic_tools
            )

            while response.stop_reason == "tool_use":
                chat_history.append({"role": "assistant", "content": response.content})
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_result = await session.call_tool(block.name, block.input)
                        result_text = tool_result.content[0].text if tool_result.content else str(tool_result)
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result_text})
                chat_history.append({"role": "user", "content": tool_results})
                response = client.messages.create(
                    model="claude-sonnet-4-6", max_tokens=4000,
                    system=system_prompt_blocks, messages=chat_history, tools=anthropic_tools
                )
            return next(block.text for block in response.content if block.type == "text"), chat_history


def fetch_city_data(city_name, country_code=None):
    try:
        url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1&format=json"
        if country_code: url += f"&countryCode={country_code}"
        geo_res = requests.get(url).json()
        if not geo_res.get('results'): return None, None, None, None, None

        lat, lon = geo_res['results'][0]['latitude'], geo_res['results'][0]['longitude']
        resolved_name = geo_res['results'][0]['name']
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,wind_direction_10m&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&timezone=auto"
        data = requests.get(url).json()

        current = data.get('current', {})
        df = pd.DataFrame({
            'Date': data['daily']['time'], 'Max Temp (°C)': data['daily']['temperature_2m_max'],
            'Min Temp (°C)': data['daily']['temperature_2m_min'],
            'Rain Probability (%)': data['daily']['precipitation_probability_max'], 'City': resolved_name
        })
        return current, df, resolved_name, lat, lon
    except:
        return None, None, None, None, None


# ==========================================
# 3. DATA
# ==========================================
NIGERIA_CITIES_DATA = [
    {"City": "Umuahia", "Lat": 5.53, "Lon": 7.49}, {"City": "Yola", "Lat": 9.20, "Lon": 12.48},
    {"City": "Uyo", "Lat": 5.04, "Lon": 7.91}, {"City": "Bauchi", "Lat": 10.31, "Lon": 9.84},
    {"City": "Yenagoa", "Lat": 4.92, "Lon": 6.26}, {"City": "Makurdi", "Lat": 7.73, "Lon": 8.54},
    {"City": "Maiduguri", "Lat": 11.83, "Lon": 13.15}, {"City": "Calabar", "Lat": 4.96, "Lon": 8.33},
    {"City": "Abakaliki", "Lat": 6.32, "Lon": 8.11}, {"City": "Benin City", "Lat": 6.33, "Lon": 5.62},
    {"City": "Enugu", "Lat": 6.45, "Lon": 7.50}, {"City": "Gombe", "Lat": 10.29, "Lon": 11.17},
    {"City": "Owerri", "Lat": 5.48, "Lon": 7.03}, {"City": "Dutse", "Lat": 11.75, "Lon": 9.33},
    {"City": "Kaduna", "Lat": 10.52, "Lon": 7.43}, {"City": "Kano", "Lat": 12.00, "Lon": 8.51},
    {"City": "Lokoja", "Lat": 7.80, "Lon": 6.74}, {"City": "Ilorin", "Lat": 8.49, "Lon": 4.54},
    {"City": "Ikeja", "Lat": 6.60, "Lon": 3.35}, {"City": "Lafia", "Lat": 8.49, "Lon": 8.51},
    {"City": "Minna", "Lat": 9.61, "Lon": 6.55}, {"City": "Abeokuta", "Lat": 7.15, "Lon": 3.35},
    {"City": "Akure", "Lat": 7.25, "Lon": 5.19}, {"City": "Oshogbo", "Lat": 7.77, "Lon": 4.55},
    {"City": "Ibadan", "Lat": 7.37, "Lon": 3.94}, {"City": "Jos", "Lat": 9.92, "Lon": 8.89},
    {"City": "Port Harcourt", "Lat": 4.81, "Lon": 7.04}, {"City": "Sokoto", "Lat": 13.06, "Lon": 5.24},
    {"City": "Jalingo", "Lat": 8.88, "Lon": 11.36}, {"City": "Gusau", "Lat": 12.16, "Lon": 6.66},
    {"City": "Abuja", "Lat": 9.05, "Lon": 7.49}, {"City": "Ogbomoso", "Lat": 8.13, "Lon": 4.25}
]

WORLD_CAPITALS_DATA = [
    {"City": "London", "Country": "UK", "Lat": 51.50, "Lon": -0.12},
    {"City": "Washington D.C.", "Country": "USA", "Lat": 38.90, "Lon": -77.03},
    {"City": "Paris", "Country": "France", "Lat": 48.85, "Lon": 2.35},
    {"City": "Tokyo", "Country": "Japan", "Lat": 35.68, "Lon": 139.69},
    {"City": "Abuja", "Country": "Nigeria", "Lat": 9.05, "Lon": 7.49},
    {"City": "Beijing", "Country": "China", "Lat": 39.90, "Lon": 116.40},
    {"City": "New Delhi", "Country": "India", "Lat": 28.61, "Lon": 77.20},
    {"City": "Canberra", "Country": "Australia", "Lat": -35.28, "Lon": 149.12},
    {"City": "Ottawa", "Country": "Canada", "Lat": 45.42, "Lon": -75.69},
    {"City": "Berlin", "Country": "Germany", "Lat": 52.52, "Lon": 13.40},
    {"City": "Moscow", "Country": "Russia", "Lat": 55.75, "Lon": 37.61},
    {"City": "Brasília", "Country": "Brazil", "Lat": -15.79, "Lon": -47.88},
    {"City": "Cairo", "Country": "Egypt", "Lat": 30.04, "Lon": 31.23},
    {"City": "Pretoria", "Country": "South Africa", "Lat": -25.74, "Lon": 28.18},
    {"City": "Riyadh", "Country": "Saudi Arabia", "Lat": 24.71, "Lon": 46.67},
    {"City": "Seoul", "Country": "South Korea", "Lat": 37.56, "Lon": 126.97},
    {"City": "Rome", "Country": "Italy", "Lat": 41.90, "Lon": 12.49},
    {"City": "Madrid", "Country": "Spain", "Lat": 40.41, "Lon": -3.70},
    {"City": "Nairobi", "Country": "Kenya", "Lat": -1.29, "Lon": 36.82},
    {"City": "Accra", "Country": "Ghana", "Lat": 5.60, "Lon": -0.18}
]


@st.cache_data(ttl=86400)
def get_all_nigerian_cities():
    try:
        url = "https://countriesnow.space/api/v0.1/countries/cities"
        res = requests.post(url, json={"country": "Nigeria"}).json()
        if not res.get("error") and res.get("data"):
            return sorted(list(set(res["data"])))
    except:
        pass
    return [c["City"] for c in NIGERIA_CITIES_DATA]


def fetch_single_city_weather(city_dict, is_tomorrow):
    try:
        lat, lon = city_dict['Lat'], city_dict['Lon']
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,precipitation_probability&daily=temperature_2m_max&timezone=auto"
        res = requests.get(url, timeout=10).json()
        day_index = 1 if is_tomorrow else 0
        if is_tomorrow:
            temp = res['daily']['temperature_2m_max'][day_index]
            rain = 0
        else:
            temp = res['current']['temperature_2m']
            rain = res['current']['precipitation_probability']
        if rain > 50:
            icon = "🌧️"
        elif rain > 20:
            icon = "⛅"
        else:
            icon = "☀️"
        label = f"{city_dict['City']}<br>{icon} {temp}°C"
        return {'City': city_dict['City'], 'Lat': lat, 'Lon': lon, 'Temp': temp, 'Rain': rain, 'Label': label,
                'Country': city_dict.get('Country', 'Nigeria')}
    except:
        return None


@st.cache_data(ttl=1800)
def fetch_batch_weather(city_list, is_tomorrow=False):
    map_data = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(fetch_single_city_weather, city, is_tomorrow) for city in city_list]
        for future in futures:
            result = future.result()
            if result is not None: map_data.append(result)
    return pd.DataFrame(map_data)


def fetch_history(lat, lon):
    try:
        end_date = (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=32)).strftime('%Y-%m-%d')
        url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max&timezone=auto"
        data = requests.get(url).json()
        return pd.DataFrame({'Date': data['daily']['time'], 'Max Temp': data['daily']['temperature_2m_max']})
    except:
        return None


def render_city_details(city_name, country_code=None):
    current1, df1, name1, lat1, lon1 = fetch_city_data(city_name, country_code)
    if df1 is None:
        st.error(f"Could not load detailed weather for '{city_name}'.")
        return

    ml_res = asyncio.run(call_mcp_tool("get_ml_3day_forecast", {"latitude": lat1, "longitude": lon1}))
    st.success(f"🤖 **Advanced ARIMA Forecast:** {ml_res}")

    if current1.get('temperature_2m', 0) > 35: st.error("🚨 Extreme Heat Alert")
    if df1.iloc[0]['Rain Probability (%)'] > 70: st.warning("🌧️ Heavy Rain Warning")

    tomorrow = df1.iloc[1]
    st.info(
        f"**☀️ Tomorrow in {name1}:** High {tomorrow['Max Temp (°C)']}°C, Rain {tomorrow['Rain Probability (%)']}%.")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Temp", f"{current1.get('temperature_2m')}°C")
    with c2:
        st.metric("Feels Like", f"{current1.get('apparent_temperature')}°C")
    with c3:
        st.metric("Humidity", f"{current1.get('relative_humidity_2m')}%")
    with c4:
        st.metric("Wind (km/h)", f"{current1.get('wind_speed_10m')}")
    with c5:
        st.metric("Direction", f"{degrees_to_compass(current1.get('wind_direction_10m'))}")

    colA, colB = st.columns(2)
    with colA:
        st.write("**7-Day Forecast**")
        melted = df1.melt(['Date', 'City'], var_name='Metric', value_name='Value')
        temp_c = alt.Chart(melted[melted['Metric'].str.contains('Temp')]).mark_line(point=True).encode(x='Date',
                                                                                                       y='Value',
                                                                                                       color='Metric')
        st.altair_chart(temp_c, use_container_width=True)
    with colB:
        st.write("**30-Day Historical Trend**")
        hist_df = fetch_history(lat1, lon1)
        if hist_df is not None:
            st.line_chart(hist_df.set_index('Date'), color="#FF4B4B")

    if st.button("🎒 Generate AI Packing List", key=f"pack_{city_name}"):
        with st.spinner("Fetching Prompt Template from Server..."):
            try:
                prompt = asyncio.run(get_mcp_prompt("packing_list_prompt", {"city": name1}))
                st.session_state.messages.append({"role": "user", "content": prompt})
                res, hist = asyncio.run(run_weather_agent(st.session_state.messages, name1))
                st.session_state.messages = hist
                st.info(res)
            except Exception as e:
                st.error(f"Error generating packing list: {e}")

    st.download_button("📥 Download Data (CSV)", df1.to_csv(index=False), f"{name1}_forecast.csv", "text/csv",
                       key=f"dl_{city_name}")


# ==========================================
# 4. UI LAYOUT
# ==========================================
if "messages" not in st.session_state: st.session_state.messages = []

with st.sidebar:
    st.header("🚨 Automated Alerts")
    try:
        alerts_text = asyncio.run(get_mcp_resource("weather://alerts"))
        if alerts_text and "No alerts" not in alerts_text and "No severe" not in alerts_text:
            st.error(alerts_text)
        else:
            st.success("No severe weather alerts in the database.")
    except Exception:
        st.info("Alerts engine is waiting for data.")

    st.divider()
    st.header("🛠️ Advanced MCP Features")
    if st.button("📄 View MCP Resource: Nigerian Cities"):
        with st.spinner("Reading Resource..."):
            try:
                resource_text = asyncio.run(get_mcp_resource("weather://nigeria_cities"))
                st.info(resource_text)
            except Exception as e:
                st.error(f"Error: {e}")

tab1, tab2, tab3 = st.tabs(["🇳🇬 Nigeria Focus", "🌍 World Capitals", "📊 Database Insights"])

with tab1:
    st.header("🇳🇬 Nigeria Weather Map")

    col1, col2, col3 = st.columns(3)
    with col1:
        map_mode = st.radio("Select Map Mode:", ["Current Weather", "Tomorrow's Forecast"], horizontal=True)
    with col2:
        map_style = st.selectbox("Map Style:", ["carto-voyager", "carto-positron", "open-street-map"])
    with col3:
        map_view = st.radio("Map View:", ["Markers", "Temperature Heatmap"], horizontal=True)

    with st.spinner("Fetching weather for 32 Nigerian cities..."):
        is_tomorrow = (map_mode == "Tomorrow's Forecast")
        map_df = fetch_batch_weather(NIGERIA_CITIES_DATA, is_tomorrow=is_tomorrow)

    if map_df is not None and not map_df.empty:
        if map_view == "Temperature Heatmap":
            fig = px.density_map(
                map_df, lat="Lat", lon="Lon", z="Temp", radius=40,
                color_continuous_scale="Thermal",
                center=dict(lat=9.0, lon=8.5), zoom=4.8,
                map_style=map_style, height=800
            )
        else:
            fig = px.scatter_map(
                map_df, lat="Lat", lon="Lon", hover_name="City", hover_data=["Temp", "Rain"],
                text="Label", size=[20] * len(map_df), color="Temp", color_continuous_scale="Thermal",
                map_style=map_style, height=800
            )
            fig.update_traces(textposition="bottom center", textfont=dict(color="black", size=12, family="Arial"))

        fig.update_layout(map=dict(bounds=dict(west=2.0, east=15.0, south=3.8, north=14.0)),
                          margin={"r": 0, "t": 0, "l": 0, "b": 0})

        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")

        st.write("### 🔍 Search Weather for Any Nigerian Town")

        if event and event.selection.points:
            clicked = event.selection.points[0]
            clicked_city = clicked.get('hovertext', 'Unknown')
            if map_view == "Markers" and clicked_city != 'Unknown':
                st.info(f"📍 You clicked on **{clicked_city}**. Loading details...")
                render_city_details(clicked_city, country_code="NG")
            else:
                st.write("Use the dropdown below to see detailed forecasts:")
        else:
            st.write("Use the dropdown below to see detailed forecasts:")

        all_ng_towns = get_all_nigerian_cities()
        map_city_names = [c["City"] for c in NIGERIA_CITIES_DATA]
        remaining_towns = [t for t in all_ng_towns if t not in map_city_names]

        selected_ng_city = st.selectbox(
            "Select or type a town:",
            options=map_city_names + remaining_towns,
            accept_new_options=True
        )

        if not (event and event.selection.points and map_view == "Markers"):
            render_city_details(selected_ng_city, country_code="NG")

with tab2:
    st.header("🌍 World Capitals Weather")
    with st.spinner("Fetching weather for World Capitals..."):
        world_df = fetch_batch_weather(WORLD_CAPITALS_DATA, is_tomorrow=False)
        world_df_tomorrow = fetch_batch_weather(WORLD_CAPITALS_DATA, is_tomorrow=True)

    if world_df is not None and world_df_tomorrow is not None:
        merged_df = world_df[['City', 'Country', 'Temp']].rename(columns={'Temp': 'Current Temp (°C)'})
        merged_df['Tomorrow Max Temp (°C)'] = world_df_tomorrow['Temp']
        st.dataframe(merged_df.sort_values(by='Current Temp (°C)', ascending=False), use_container_width=True,
                     hide_index=True)

        st.write("### 🔍 Select a Capital for Detailed Forecast")
        selected_capital = st.selectbox("Choose a world capital:", [c["City"] for c in WORLD_CAPITALS_DATA])
        render_city_details(selected_capital)

with tab3:
    st.header("📊 Database Insights (SQLite)")
    st.write("This tab reads directly from your local `weather_history.db` database.")

    if os.path.exists("weather_history.db"):
        conn = sqlite3.connect("weather_history.db")
        db_df = pd.read_sql_query("SELECT * FROM weather_logs", conn)
        conn.close()

        if not db_df.empty:
            st.write(f"**Total Weather Logs Saved:** {len(db_df)}")

            st.write("**Temperature History by City**")
            chart = alt.Chart(db_df).mark_line(point=True).encode(
                x='date:T',
                y='temperature:Q',
                color='city:N',
                tooltip=['city', 'date', 'temperature', 'rain_probability']
            ).properties(height=400)
            st.altair_chart(chart, use_container_width=True)

            with st.expander("📄 View Raw Database Records"):
                st.dataframe(db_df, use_container_width=True)
        else:
            st.info("The database is empty. Start searching for cities to populate it!")
    else:
        st.warning("Database not found. Search for a city to initialize it.")

st.divider()
st.subheader("💬 Ask the Weather Assistant")
for msg in st.session_state.messages:
    if msg["role"] == "user" and isinstance(msg["content"], str):
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            for b in msg["content"]:
                if b.type == "text": st.markdown(b.text)

if prompt := st.chat_input("Ask anything..."):
    with st.chat_message("user"): st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Thinking..."):
        res, hist = asyncio.run(run_weather_agent(st.session_state.messages, "Global Weather"))
        st.session_state.messages = hist
        with st.chat_message("assistant"): st.markdown(res)