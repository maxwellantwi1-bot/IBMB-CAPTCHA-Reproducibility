import os
import csv
from modules.logger import log_event

def export_log_to_csv(row):
    """Export a single log row to CSV"""
    try:
        os.makedirs("datasets", exist_ok=True)

        FILE = os.path.join("datasets", "human_dataset.csv")

        # ✅ FIXED HEADERS (DO NOT CHANGE ORDER)
        keys = [
            "score1",
            "captcha_accuracy",
            "image_correct",
            "final_score",
            "decision",
            "mouse_path_len",
            "click_count",
            "time_taken"
        ]

        file_exists = os.path.isfile(FILE)

        # ✅ Ensure all keys exist in row, defaulting missing ones to 0
        export_row = {key: row.get(key, 0) for key in keys}

        with open(FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)

            # ✅ Write header ONLY if file is new
            if not file_exists:
                writer.writeheader()

            writer.writerow(export_row)
            
        log_event(f"Data exported to {FILE}")

    except Exception as e:
        log_event(f"CSV Export Error: {e}", level="ERROR")
