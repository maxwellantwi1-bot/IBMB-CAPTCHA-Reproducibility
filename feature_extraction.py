import numpy as np
import os

# ⏺️ Import logger
from modules.logger import log_event

def extract_features(data):
    """
    Extract behavioral features from user interaction data
    
    ⚠️ IMPORTANT: This function now returns ONLY behavioral features
    that are available in REAL TIME without knowing CAPTCHA answers.
    
    CAPTCHA performance metrics (captcha_accuracy, image_correct) are
    now stored as internal variables and NOT returned in features.
    They will be added separately by app.py when available.
    
    Args:
        data: Dictionary containing mouse_path, click_times, time_taken
    
    Returns:
        Dictionary with extracted behavioral features ONLY
    """
    mouse_path = data.get("mouse_path", [])
    click_times = data.get("click_times", [])
    time_taken = data.get("time_taken", 0)
    
    # ⏺️ INTERNAL USE ONLY - NOT returned in features (prevents leakage)
    # These are kept for app.py to use separately, but NOT for model features
    captcha_accuracy = data.get("captcha_accuracy", 0.5)
    image_correct = data.get("image_correct", 0)
    
    click_count = len(click_times)
    
    # Calculate average mouse speed
    if len(mouse_path) < 2:
        avg_speed = 0
        mouse_path_len = len(mouse_path)
    else:
        distances = []
        for i in range(1, len(mouse_path)):
            x1, y1 = mouse_path[i-1]
            x2, y2 = mouse_path[i]
            dist = ((x2-x1)**2 + (y2-y1)**2)**0.5
            distances.append(dist)
        avg_speed = np.mean(distances)
        mouse_path_len = len(mouse_path)
    
    # Calculate click intervals
    if len(click_times) > 1:
        click_intervals = np.diff(click_times)
        click_interval_mean = np.mean(click_intervals)
        click_interval_std = np.std(click_intervals)
    else:
        click_interval_mean = 0
        click_interval_std = 0
    
    # ⏺️ CRITICAL CHANGE: Return ONLY behavioral features (no CAPTCHA performance)
    # This prevents data leakage - these features are available in REAL TIME
    features = {
        "avg_speed": float(avg_speed),
        "click_interval_mean": float(click_interval_mean),
        "click_interval_std": float(click_interval_std),
        "click_count": click_count,
        "time_taken": float(time_taken),
        "mouse_path_len": mouse_path_len
        # ⚠️ REMOVED: "captcha_accuracy" and "image_correct" - these cause leakage!
    }
    
    # Store CAPTCHA performance separately for app.py to use in logging only
    # These are NOT returned in features dict to prevent model leakage
    internal_captcha_data = {
        "captcha_accuracy": float(captcha_accuracy),
        "image_correct": image_correct
    }
    
    # LOG FEATURES (behavioral only)
    log_event(f"Behavioral features extracted (no leakage): {features}")
    
    # Optional: Also log that CAPTCHA data was received but NOT used in features
    if captcha_accuracy != 0.5 or image_correct != 0:
        log_event(f"CAPTCHA performance data received (stored separately, NOT in features): {internal_captcha_data}")
    
    return features


def extract_behavioral_features_only(data):
    """
    EXTRACT ONLY behavioral features - NO CAPTCHA performance metrics.
    This is the production-safe version that should be used for model prediction.
    
    This function ensures NO data leakage by strictly returning only
    features that can be measured without knowing CAPTCHA answers.
    
    Args:
        data: Dictionary containing mouse_path, click_times, time_taken
    
    Returns:
        Dictionary with extracted behavioral features ONLY
    """
    mouse_path = data.get("mouse_path", [])
    click_times = data.get("click_times", [])
    time_taken = data.get("time_taken", 0)
    
    click_count = len(click_times)
    
    # Calculate average mouse speed
    if len(mouse_path) < 2:
        avg_speed = 0
        mouse_path_len = len(mouse_path)
    else:
        distances = []
        for i in range(1, len(mouse_path)):
            x1, y1 = mouse_path[i-1]
            x2, y2 = mouse_path[i]
            dist = ((x2-x1)**2 + (y2-y1)**2)**0.5
            distances.append(dist)
        avg_speed = np.mean(distances)
        mouse_path_len = len(mouse_path)
    
    # Calculate click intervals
    if len(click_times) > 1:
        click_intervals = np.diff(click_times)
        click_interval_mean = np.mean(click_intervals)
        click_interval_std = np.std(click_intervals)
    else:
        click_interval_mean = 0
        click_interval_std = 0
    
    # Return ONLY behavioral features (production-safe)
    features = {
        "avg_speed": float(avg_speed),
        "click_interval_mean": float(click_interval_mean),
        "click_interval_std": float(click_interval_std),
        "click_count": click_count,
        "time_taken": float(time_taken),
        "mouse_path_len": mouse_path_len
    }
    
    log_event(f"Production-safe behavioral features: {features}")
    
    return features


def extract_features_with_captcha(data):
    """
    Extract ALL features including CAPTCHA performance.
    
    ⚠️ WARNING: This function should ONLY be used for:
    1. Training data collection (where we know the answers)
    2. Post-hoc analysis
    
    DO NOT use this for real-time predictions - it causes data leakage!
    
    Args:
        data: Dictionary containing mouse_path, click_times, time_taken,
              AND captcha_accuracy, image_correct
    
    Returns:
        Dictionary with ALL features (including CAPTCHA performance)
    """
    # First get behavioral features
    features = extract_behavioral_features_only(data)
    
    # Add CAPTCHA performance (for training ONLY)
    features["captcha_accuracy"] = float(data.get("captcha_accuracy", 0.5))
    features["image_correct"] = data.get("image_correct", 0)
    
    log_event(f"⚠️ WARNING: Full features with CAPTCHA data (training only): {features}")
    
    return features


def get_behavioral_feature_names():
    """
    Return the list of behavioral feature names (production-safe)
    """
    return [
        "avg_speed",
        "click_interval_mean", 
        "click_interval_std",
        "click_count",
        "time_taken",
        "mouse_path_len"
    ]


def get_all_feature_names():
    """
    Return ALL feature names including CAPTCHA performance (training only)
    """
    return get_behavioral_feature_names() + ["captcha_accuracy", "image_correct"]
