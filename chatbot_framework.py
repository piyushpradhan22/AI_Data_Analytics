# Chatbot Framework using Google Gemini and LangGraph
# Tools: Weather, Population, Data Transformation (Text-to-SQL)

import pandas as pd
import sqlite3
from typing import Any, Dict

# Load CSVs into DataFrames

# --- Data Loading and DB Setup ---
weather_df = pd.read_csv('data/weather.csv')
population_df = pd.read_csv('data/population.csv')

conn = sqlite3.connect(':memory:')
weather_df.to_sql('weather', conn, index=False, if_exists='replace')
population_df.to_sql('population', conn, index=False, if_exists='replace')

# --- Tool Registry ---
TOOLS = {}

def register_tool(name):
    def decorator(cls):
        TOOLS[name] = cls()
        return cls
    return decorator

# --- Tool Base Class ---
class Tool:
    def run(self, query: str, context: Dict[str, Any] = None) -> str:
        raise NotImplementedError

# --- Import Tool Modules ---
from tools import WeatherTool, PopulationTool, DataTransformationTool

# --- Register Tools ---
register_tool('weather')(WeatherTool)
register_tool('population')(PopulationTool)
register_tool('data_transformation')(DataTransformationTool)

# --- LLM Integration Points ---


# Load environment variables from .env file
import os
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai


def call_gemini(prompt: str) -> str:
    """
    Calls Google Gemini API with the given prompt and returns the response text.
    """
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        return 'Error: GOOGLE_API_KEY environment variable not set.'
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('models/gemini-2.0-flash')
    response = model.generate_content(prompt)
    return response.text.strip() if hasattr(response, 'text') else str(response)

def select_tools(user_query: str) -> list:
    """
    Use LLM to select which tool(s) to use based on the user query.
    Adds debug output and robust matching.
    """
    # Heuristic: route aggregation/superlative queries to data_transformation
    agg_keywords = [
        'average', 'mean', 'sum', 'total', 'maximum', 'minimum', 'max', 'min', 'highest', 'lowest', 'most', 'least', 'top', 'bottom', 'largest', 'smallest'
    ]
    if any(word in user_query.lower() for word in agg_keywords):
        return ['data_transformation']
    # Otherwise, use LLM for tool selection
    prompt = f"""
    You are a tool selector for a chatbot. Available tools: weather, population, data_transformation.
    Given the user query, return a comma-separated list of tool names to use. Only use the exact tool names.
    User query: {user_query}
    """
    response = call_gemini(prompt)
    print(f"[DEBUG] Gemini tool selection response: {response}")
    # Normalize and robustly match tool names
    response_lower = response.lower()
    selected = []
    for tool in TOOLS:
        if tool in response_lower:
            selected.append(tool)
    return selected

def generate_sql(user_query: str, table: str, columns: list) -> str:
    """
    Use LLM to generate SQL from user query, table, and columns.
    """
    prompt = f"""
    You are an expert at converting natural language to SQL.
    Table: {table}
    Columns: {', '.join(columns)}
    User query: {user_query}
    Generate a valid SQLite SQL query to answer the question.
    Use the exact column names as shown above, including spaces and special characters, and always enclose them in square brackets (e.g., [2022 Population]).
    Do not use backticks or quotes for column names, only square brackets.
    Output only the SQL query, nothing else.
    """
    return call_gemini(prompt)

# --- Main Chatbot Logic ---
def chatbot_respond(user_query: str) -> str:
    context = {'conn': conn}
    selected_tools = select_tools(user_query)
    print(f"[INFO] Tools selected by model: {selected_tools}")
    if not selected_tools:
        return "Sorry, I couldn't understand your request."
    responses = []
    for tool_name in selected_tools:
        tool = TOOLS[tool_name]
        if tool_name == 'data_transformation':
            # For demo: try both tables, real logic should use LLM to pick table
            # Here, just use population table as example
            columns = list(population_df.columns)
            sql = generate_sql(user_query, 'population', columns)
            context['sql'] = sql
        responses.append(tool.run(user_query, context))
    return '\n'.join(responses)

if __name__ == '__main__':
    print('Chatbot started. Type your question or "exit" to quit.')
    while True:
        user_query = input('You: ')
        if user_query.lower() in ['exit', 'quit']:
            break
        print('Bot:', chatbot_respond(user_query))
