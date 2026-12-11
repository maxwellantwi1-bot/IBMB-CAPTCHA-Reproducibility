import os

# ⏺️ Import logger
from modules.logger import log_event

# ⏺️Path to dataset (for possible threshold normalization)
DATASET_FILE = os.path.join("datasets", "human_dataset.csv")


def compute_score(features):
    avg_speed = features.get("avg_speed", 0)
    click_interval = features.get("click_interval", 0)
    time_taken = features.get("time_taken", 0)
    click_count = features.get("click_count", 0)

    # ⏺️ BETTER NORMALIZATION (based on human behavior)
    speed_score = min(avg_speed / 20, 1)          
    click_score = min(click_interval / 2, 1)      
    time_score = min(time_taken / 10, 1)           
    click_count_score = min(click_count / 7, 1)   

    final_score = (
        0.35 * speed_score +
        0.25 * click_score +
        0.2 * time_score +
        0.2 * click_count_score
    )

    log_event(f"Score computed: {final_score} from features {features}")

    return final_score
