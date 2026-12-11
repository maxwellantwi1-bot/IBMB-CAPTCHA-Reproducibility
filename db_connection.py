from pymongo import MongoClient
from config import MONGO_URI, DB_NAME
from modules.logger import log_event   # ⏺️ NEW

def get_db():
    try:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        log_event("Database connection established")   # ⏺️ LOG
        return db
    except Exception as e:
        log_event(f"Database connection failed: {e}")  # ⏺️ LOG
        raise
