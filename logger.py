import datetime
import os
import csv

LOG_FILE = "system.log"

def log_event(message, level="INFO"):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Replace problematic symbols just in case
    safe_message = message.replace("→", "-")

    log_entry = f"{timestamp} - {level} - {safe_message}\n"

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log_entry)


def export_log_to_csv(row):
    try:
        os.makedirs("datasets", exist_ok=True)

        FILE = os.path.join("datasets", "human_dataset.csv")

        # Define headers in the correct order
        keys = [
            "captcha_accuracy",
            "image_correct", 
            "final_score",
            "decision",
            "mouse_path_len",
            "click_count",
            "time_taken"
        ]

        # Check if file exists BEFORE opening
        file_exists = os.path.isfile(FILE)
        
        # Create the row with only the keys we want (in correct order)
        export_row = {}
        for key in keys:
            export_row[key] = row.get(key, 0)
        
        # Open file and write
        with open(FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            
            # Write header only if file is new or empty
            if not file_exists or os.path.getsize(FILE) == 0:
                writer.writeheader()
                log_event(f"Created new CSV file with headers: {keys}")
            
            writer.writerow(export_row)
            log_event(f"Data exported to {FILE}: {export_row}")

    except Exception as e:
        log_event(f"CSV Export Error: {e}", level="ERROR")
