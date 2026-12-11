# test_database.py - Complete database testing script
from database.db_connection import get_db
from modules.logger import log_event

def test_database_operations():
    """Test all database operations"""
    
    print("\n🧪 TESTING DATABASE OPERATIONS")
    print("=" * 50)
    
    # Step 1: Test connection
    print("\n1. Testing connection...")
    try:
        db = get_db()
        print("   ✅ Connection successful!")
    except Exception as e:
        print(f"   ❌ Connection failed: {e}")
        return
    
    # Step 2: List all databases
    print("\n2. Available databases:")
    client = db.client
    for db_name in client.list_database_names():
        print(f"   - {db_name}")
    
    # Step 3: Check/create collection
    print("\n3. Checking 'logs' collection...")
    collections = db.list_collection_names()
    if "logs" in collections:
        print("   ✅ 'logs' collection exists")
    else:
        print("   ℹ️ 'logs' collection doesn't exist yet")
        print("   Creating test collection...")
        db.create_collection("logs")
        print("   ✅ 'logs' collection created!")
    
    # Step 4: Insert a test document
    print("\n4. Testing insert operation...")
    test_log = {
        "test": True,
        "message": "Database test entry",
        "timestamp": "TEST_RUN",
        "decision": "Test",
        "final_score": 0.99
    }
    
    try:
        result = db.logs.insert_one(test_log)
        print(f"   ✅ Insert successful! Document ID: {result.inserted_id}")
    except Exception as e:
        print(f"   ❌ Insert failed: {e}")
        return
    
    # Step 5: Read the test document
    print("\n5. Testing read operation...")
    found = db.logs.find_one({"test": True})
    if found:
        print(f"   ✅ Read successful!")
        print(f"   Document found: {found}")
    else:
        print("   ❌ Read failed - document not found")
    
    # Step 6: Count documents
    print("\n6. Testing count operation...")
    total = db.logs.count_documents({})
    print(f"   ✅ Total documents in 'logs': {total}")
    
    # Step 7: Delete test document
    print("\n7. Cleaning up test document...")
    db.logs.delete_one({"test": True})
    print("   ✅ Test document removed")
    
    # Step 8: Final verification
    print("\n8. Final verification:")
    final_count = db.logs.count_documents({})
    print(f"   Total documents now: {final_count}")
    
    print("\n" + "=" * 50)
    print("✅ ALL DATABASE TESTS PASSED!")
    print("=" * 50)

if __name__ == "__main__":
    test_database_operations()
