from dotenv import load_dotenv
import os

load_dotenv()

ASTRA_DB_API = os.getenv("ASTRA_DB_API")
ASTRA_DB_TOKEN = os.getenv("ASTRA_DB_TOKEN")
ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
