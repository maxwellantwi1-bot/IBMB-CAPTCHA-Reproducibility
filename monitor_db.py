# monitor_db.py - Real-time database monitor
from database.db_connection import get_db
import time
from datetime import datetime

def monitor_database(interval=5):
    """
    Monitor database changes in real-time
    interval: seconds between checks
    """
    db = get_db()
    print("🔍 Monitoring database for new entries...")
    print("Press Ctrl+C to stop\n")
    
    last_count = db.logs.count_documents({})
    print(f"Initial count: {last_count} logs")
    
    try:
        while True:
            time.sleep(interval)
            current_count = db.logs.count_documents({})
            
            if current_count > last_count:
                new_logs = current_count - last_count
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 📝 {new_logs} new log(s) added!")
                
                # Show the latest log
                latest = db.logs.find().sort("_id", -1).limit(1)
                for log in latest:
                    print(f"   Decision: {log.get('decision', 'N/A')}")
                    print(f"   Score: {log.get('final_score', 'N/A')}")
                    print(f"   Time: {log.get('time_taken', 0)} seconds")
                
                last_count = current_count
                print(f"   Total logs: {last_count}")
                
    except KeyboardInterrupt:
        print(f"\n\n📊 Monitoring stopped. Final count: {last_count} logs")

if __name__ == "__main__":
    monitor_database()
