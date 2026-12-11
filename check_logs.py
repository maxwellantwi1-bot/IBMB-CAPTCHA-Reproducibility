# check_logs.py - ENHANCED VERSION
from database.db_connection import get_db
from datetime import datetime

def check_database_status():
    """Complete database health check"""
    
    print("=" * 60)
    print("IMBC CAPTCHA - DATABASE STATUS CHECK")
    print("=" * 60)
    
    try:
        # Connect to database
        db = get_db()
        print("✅ Database connection: SUCCESS")
        
        # Check if 'logs' collection exists
        collections = db.list_collection_names()
        
        if "logs" in collections:
            print("✅ 'logs' collection: EXISTS")
            
            # Count total documents
            total_logs = db.logs.count_documents({})
            print(f"📊 Total logs stored: {total_logs}")
            
            if total_logs > 0:
                print("\n" + "=" * 60)
                print("RECENT ACTIVITIES (Last 5 entries)")
                print("=" * 60)
                
                # Get last 5 logs, newest first
                recent_logs = db.logs.find().sort("_id", -1).limit(5)
                
                for i, log in enumerate(recent_logs, 1):
                    print(f"\n--- Log Entry #{i} ---")
                    print(f"  Decision: {log.get('decision', 'N/A')}")
                    print(f"  Score: {log.get('final_score', 'N/A')}")
                    print(f"  Image Correct: {'Yes' if log.get('image_correct') else 'No'}")
                    print(f"  Click Count: {log.get('click_count', 0)}")
                    print(f"  Mouse Path Length: {log.get('mouse_path_len', 0)}")
                    print(f"  Time Taken: {log.get('time_taken', 0)} seconds")
                    print(f"  Accuracy: {log.get('captcha_accuracy', 0):.2%}")
                    
                    # Show timestamp if available
                    if '_id' in log:
                        print(f"  ID: {log['_id']}")
                
                # Statistics summary
                print("\n" + "=" * 60)
                print("STATISTICS SUMMARY")
                print("=" * 60)
                
                # Count by decision type
                human_count = db.logs.count_documents({"decision": "Human"})
                bot_count = db.logs.count_documents({"decision": "Bot"})
                uncertain_count = db.logs.count_documents({"decision": "Uncertain"})
                
                print(f"  Humans verified: {human_count}")
                print(f"  Bots rejected: {bot_count}")
                print(f"  Uncertain (escalated): {uncertain_count}")
                
                # Average scores
                pipeline = [
                    {"$group": {
                        "_id": None,
                        "avg_score": {"$avg": "$final_score"},
                        "avg_time": {"$avg": "$time_taken"},
                        "avg_clicks": {"$avg": "$click_count"}
                    }}
                ]
                
                stats = list(db.logs.aggregate(pipeline))
                if stats:
                    print(f"\n  Average Score: {stats[0]['avg_score']:.3f}")
                    print(f"  Average Time: {stats[0]['avg_time']:.2f} seconds")
                    print(f"  Average Clicks: {stats[0]['avg_clicks']:.1f}")
                
            else:
                print("⚠️ No logs found! The database is empty.")
                print("   Try completing a CAPTCHA first, then run this script again.")
                
        else:
            print("❌ 'logs' collection: DOES NOT EXIST")
            print("   This is normal if no CAPTCHA has been completed yet.")
            print("   The collection will be created automatically when you submit your first CAPTCHA.")
            
    except Exception as e:
        print(f"❌ Database Error: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure MongoDB is installed")
        print("2. Start MongoDB service: 'mongod' or 'net start MongoDB'")
        print("3. Check if MongoDB is running on port 27017")
        
    print("\n" + "=" * 60)

if __name__ == "__main__":
    check_database_status()
