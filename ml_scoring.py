# modules/ml_scoring.py - MODIFIED to use ONLY behavioral features
"""
ML-based scoring engine that uses the trained Random Forest model
"""
import os
import joblib
import numpy as np
import json
import glob
from modules.logger import log_event

# Global variables for model
_ml_model = None
_feature_columns = None
_current_version = None

def get_latest_model_info():
    """Get information about the latest model version"""
    models_dir = "models"
    latest_info_path = os.path.join(models_dir, "latest_version.json")
    
    if os.path.exists(latest_info_path):
        with open(latest_info_path, 'r') as f:
            return json.load(f)
    return None

def load_ml_model():
    """Load the latest trained ML model (lazy loading with versioning)"""
    global _ml_model, _feature_columns, _current_version
    
    if _ml_model is None:
        models_dir = "models"
        
        # Try to load latest version info
        latest_info = get_latest_model_info()
        
        if latest_info:
            version = latest_info["latest_version"]
            model_path = os.path.join(models_dir, f"random_forest_model_v{version}.pkl")
            features_path = os.path.join(models_dir, f"feature_columns_v{version}.txt")
            _current_version = version
        else:
            # Fallback to old naming convention
            model_path = os.path.join(models_dir, "random_forest_model.pkl")
            features_path = os.path.join(models_dir, "feature_columns.txt")
            _current_version = 1
        
        if not os.path.exists(model_path):
            log_event(f"ML model not found at {model_path}, using rule-based scoring", "WARNING")
            return None, None
        
        _ml_model = joblib.load(model_path)
        
        if os.path.exists(features_path):
            with open(features_path, 'r') as f:
                _feature_columns = [line.strip() for line in f.readlines()]
        else:
            # ⏺️ MODIFIED: Default to ONLY behavioral features
            _feature_columns = ['mouse_path_len', 'click_count', 'time_taken']
        
        log_event(f"ML model loaded from {model_path} (Version {_current_version})")
        log_event(f"Model expects features: {_feature_columns}")
    
    return _ml_model, _feature_columns

def get_model_version():
    """Get the currently loaded model version"""
    if _current_version is None:
        load_ml_model()
    return _current_version

def compute_ml_score(features):
    """
    Compute score using trained ML model
    
    Args:
        features: Dictionary from feature_extraction
    
    Returns:
        score: Float between 0-1 (probability of being Human)
    """
    model, feature_columns = load_ml_model()
    
    if model is None:
        # Fallback to rule-based scoring
        log_event("Using rule-based scoring (model not available)", "WARNING")
        return compute_rule_based_score(features)
    
    try:
        # ⏺️ MODIFIED: Build feature vector from available features
        # The model now expects ONLY: mouse_path_len, click_count, time_taken
        feature_vector = []
        
        for col in feature_columns:
            if col == 'mouse_path_len':
                # Use directly from features
                value = features.get('mouse_path_len', 0)
            elif col == 'click_count':
                value = features.get('click_count', 0)
            elif col == 'time_taken':
                value = features.get('time_taken', 0)
            else:
                # For any other features, try to get them
                value = features.get(col, 0)
            
            feature_vector.append(value)
        
        # Predict probability
        X = np.array(feature_vector).reshape(1, -1)
        probability = model.predict_proba(X)[0][1]  # Probability of Human
        
        log_event(f"ML Score: {probability:.3f} from behavioral features: {dict(zip(feature_columns, feature_vector))} (Model v{get_model_version()})")
        return probability
        
    except Exception as e:
        log_event(f"ML prediction error: {e}, using rule-based fallback", "ERROR")
        return compute_rule_based_score(features)

def compute_rule_based_score(features):
    """
    Original rule-based scoring as fallback
    Now uses ONLY behavioral features
    """
    # Extract behavioral features only
    mouse_path_len = features.get("mouse_path_len", 0)
    click_count = features.get("click_count", 0)
    time_taken = features.get("time_taken", 0)
    
    # Normalize features (these values are typical for humans)
    # Humans: mouse_path_len ~100-500, click_count ~5-10, time_taken ~5-15 seconds
    # Bots: mouse_path_len ~10-50, click_count ~2-5, time_taken ~1-3 seconds
    
    path_score = min(mouse_path_len / 200, 1)      # 200+ path length = max score
    click_score = min(click_count / 8, 1)          # 8+ clicks = max score  
    time_score = min(time_taken / 10, 1)           # 10+ seconds = max score
    
    final_score = (
        0.4 * path_score +
        0.3 * click_score +
        0.3 * time_score
    )
    
    log_event(f"Rule-based score: {final_score:.3f} (path={mouse_path_len}, clicks={click_count}, time={time_taken:.1f}s)")
    return final_score
