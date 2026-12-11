# modules/model_trainer.py - MODIFIED to use ONLY behavioral features
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import joblib
import os
import json
from datetime import datetime
import glob
import hashlib
from pathlib import Path

# Fixed logger import
try:
    from modules.logger import log_event
except ImportError:
    def log_event(message, level="INFO"):
        print(f"[{level}] {message}")

def get_next_model_version():
    """
    Get the next available model version number
    """
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # Find all existing model files
    existing_models = glob.glob(os.path.join(models_dir, "random_forest_model_v*.pkl"))
    
    if not existing_models:
        return 1
    
    # Extract version numbers
    versions = []
    for model_path in existing_models:
        filename = os.path.basename(model_path)
        # Extract version number from filename like "random_forest_model_v3.pkl"
        try:
            version = int(filename.split('_v')[1].split('.')[0])
            versions.append(version)
        except:
            continue
    
    if not versions:
        return 1
    
    return max(versions) + 1

def save_model_with_version(model, feature_columns, version, metadata):
    """
    Save model with version number and metadata
    """
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # Versioned filenames
    model_filename = f"random_forest_model_v{version}.pkl"
    features_filename = f"feature_columns_v{version}.txt"
    metadata_filename = f"model_metadata_v{version}.json"
    
    model_path = os.path.join(models_dir, model_filename)
    features_path = os.path.join(models_dir, features_filename)
    metadata_path = os.path.join(models_dir, metadata_filename)
    
    # Save model
    joblib.dump(model, model_path)
    
    # Save feature columns
    with open(features_path, 'w') as f:
        for col in feature_columns:
            f.write(f"{col}\n")
    
    # Save metadata
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Also create/update a symlink or pointer file to latest version
    latest_info = {
        "latest_version": version,
        "latest_model": model_filename,
        "updated_at": metadata["training_timestamp"]
    }
    
    with open(os.path.join(models_dir, "latest_version.json"), 'w') as f:
        json.dump(latest_info, f, indent=2)
    
    log_event(f"Model version {version} saved to {model_path}")
    
    return model_path, version

def load_latest_model():
    """
    Load the latest trained model
    """
    models_dir = "models"
    latest_info_path = os.path.join(models_dir, "latest_version.json")
    
    if not os.path.exists(latest_info_path):
        print("⚠️ No trained model found. Please train a model first.")
        return None, None, None
    
    with open(latest_info_path, 'r') as f:
        latest_info = json.load(f)
    
    version = latest_info["latest_version"]
    model_path = os.path.join(models_dir, f"random_forest_model_v{version}.pkl")
    features_path = os.path.join(models_dir, f"feature_columns_v{version}.txt")
    
    if not os.path.exists(model_path):
        print(f"⚠️ Model version {version} not found at {model_path}")
        return None, None, None
    
    model = joblib.load(model_path)
    
    # Load feature columns
    if os.path.exists(features_path):
        with open(features_path, 'r') as f:
            feature_columns = [line.strip() for line in f.readlines()]
    else:
        # ⏺️ MODIFIED: Default to ONLY behavioral features
        feature_columns = ['mouse_path_len', 'click_count', 'time_taken']
    
    return model, feature_columns, version

def find_latest_dataset():
    """
    Automatically find the most recent complete dataset
    PRIORITY 1: complete_dataset_cleaned.csv
    PRIORITY 2: Any complete_dataset_*.csv (excluding cleaned)
    PRIORITY 3: Any *_cleaned.csv file
    PRIORITY 4: Any other CSV file in datasets folder
    """
    datasets_dir = "datasets"
    
    if not os.path.exists(datasets_dir):
        print(f"❌ Datasets directory not found: {datasets_dir}")
        return None
    
    print(f"\n🔍 Searching for dataset in '{datasets_dir}'...")
    
    # PRIORITY 1: Look for complete_dataset_cleaned.csv (exact match)
    cleaned_dataset = os.path.join(datasets_dir, "complete_dataset_cleaned.csv")
    if os.path.exists(cleaned_dataset):
        print(f"   ✅ Found prioritized cleaned dataset: complete_dataset_cleaned.csv")
        return cleaned_dataset
    
    # PRIORITY 2: Look for any complete_dataset_*.csv (excluding cleaned)
    complete_files = glob.glob(os.path.join(datasets_dir, "complete_dataset_*.csv"))
    complete_files = [f for f in complete_files if 'cleaned' not in f.lower()]
    
    if complete_files:
        latest_file = max(complete_files, key=os.path.getmtime)
        print(f"   ⚠️ Cleaned dataset not found. Using: {os.path.basename(latest_file)}")
        print(f"   💡 Tip: Run clean_data.py first to create cleaned dataset")
        return latest_file
    
    # PRIORITY 3: Look for any *_cleaned.csv files
    cleaned_files = glob.glob(os.path.join(datasets_dir, "*_cleaned.csv"))
    if cleaned_files:
        latest_file = max(cleaned_files, key=os.path.getmtime)
        print(f"   ⚠️ Using alternative cleaned file: {os.path.basename(latest_file)}")
        return latest_file
    
    # PRIORITY 4: Fallback to any CSV file
    all_csv = glob.glob(os.path.join(datasets_dir, "*.csv"))
    # Exclude bot-only datasets if possible
    all_csv = [f for f in all_csv if 'bot_dataset' not in f.lower()]
    
    if all_csv:
        latest_file = max(all_csv, key=os.path.getmtime)
        print(f"   ⚠️ Using fallback dataset: {os.path.basename(latest_file)}")
        return latest_file
    
    print(f"   ❌ No dataset found in {datasets_dir}")
    return None

def save_heldout_report(model, X_train, X_test, y_train, y_test,
                        y_pred, version, dataset_path):
    """Save the actual test predictions from this training run, without refitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score, roc_auc_score

    output_dir = Path("heldout_results") / f"model_v{version}"
    output_dir.mkdir(parents=True, exist_ok=False)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics = {
        "version": int(version), "evaluation_scope": "held_out_20_percent",
        "total_dataset_records": int(len(X_train) + len(X_test)),
        "training_records": int(len(X_train)), "test_records": int(len(X_test)),
        "test_bots": int((y_test == 0).sum()),
        "test_humans": int((y_test == 1).sum()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "FAR": fp / (tn + fp) if tn + fp else None,
        "FRR": fn / (fn + tp) if fn + tp else None,
        "confusion_matrix": matrix.tolist(), "class_order": ["Bot", "Human"],
        "prediction_rule": "model.predict (classifier default; not the two-stage application policy)",
        "split": {"test_size": 0.2, "random_state": 42, "stratify": "y"},
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "label_source": "ground_truth" if "ground_truth" in pd.read_csv(dataset_path, nrows=0).columns else "decision_proxy_NOT_verified_ground_truth"
    }
    probabilities = model.predict_proba(X_test)
    human_column = list(model.classes_).index(1)
    human_probabilities = probabilities[:, human_column]
    metrics["auc_roc"] = (float(roc_auc_score(y_test, human_probabilities))
                          if y_test.nunique() == 2 else None)
    metrics["model_sha256"] = hashlib.sha256(
        (Path("models") / f"random_forest_model_v{version}.pkl").read_bytes()
    ).hexdigest()
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)

    # Persist the exact model features and labels used for this run.
    for name, features, labels in [("train", X_train, y_train), ("test", X_test, y_test)]:
        partition = features.copy()
        partition.insert(0, "source_row_index", features.index)
        partition["ground_truth"] = labels.map({0: "Bot", 1: "Human"})
        if metrics["label_source"] != "ground_truth":
            partition.rename(columns={"ground_truth": "proxy_label"}, inplace=True)
        partition.to_csv(output_dir / f"{name}_partition.csv", index=False)
    predictions = pd.DataFrame({
        "source_row_index": X_test.index,
        "actual": y_test.to_numpy(), "predicted": y_pred,
        "human_probability": human_probabilities
    })
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    heatmap = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(heatmap, ax=ax)
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["Bot", "Human"], yticklabels=["Bot", "Human"],
           xlabel="Predicted label", ylabel="Actual label",
           title=f"Model v{version}: held-out 20% test set (n={len(y_test)})")
    for (row, column), value in __import__("numpy").ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center", fontsize=18,
                color="white" if value > matrix.max() / 2 else "black")
    fig.tight_layout()
    image_path = output_dir / f"confusion_matrix_v{version}_test20.png"
    fig.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nHELD-OUT 20% TEST CONFUSION MATRIX")
    print(f"   Model v{version}: {len(X_train)} train; {len(X_test)} test")
    print(f"   TN={tn}; FP={fp}; FN={fn}; TP={tp}")
    for metric in ["accuracy", "precision", "recall", "f1_score", "FAR", "FRR", "auc_roc"]:
        value = metrics[metric]
        print(f"   {metric}: {value:.4%}" if value is not None else f"   {metric}: unavailable")
    print(f"   Test figure and supporting results: {output_dir.resolve()}")
    if metrics["label_source"] != "ground_truth":
        print("   WARNING: Labels are prediction proxies, not verified ground truth.")
    return metrics


def train_model(dataset_path=None):
    """
    Train Random Forest model using ONLY behavioral features
    (No CAPTCHA performance metrics - these aren't available in production!)
    Supports versioning - old models are preserved
    PRIORITIZES complete_dataset_cleaned.csv
    """
    print("="*60)
    print("🤖 TRAINING RANDOM FOREST MODEL (Behavioral Features Only)")
    print("="*60)
    print("\n⚠️ NOTE: Training with ONLY behavioral features:")
    print("   - mouse_path_len (mouse movement length)")
    print("   - click_count (number of clicks)")
    print("   - time_taken (time spent on CAPTCHA)")
    print("   (CAPTCHA performance metrics are NOT used - they're not available in production!)")
    print("="*60)
    
    # Find dataset if not specified
    if dataset_path is None:
        dataset_path = find_latest_dataset()
        
        if dataset_path is None:
            print("\n❌ No dataset found!")
            print("\nPlease ensure you have a dataset in the 'datasets' folder:")
            print("   - complete_dataset_cleaned.csv (PREFERRED)")
            print("   - complete_dataset_*.csv")
            print("   - or any *_cleaned.csv file")
            print("\n💡 Run clean_data.py first to create the cleaned dataset")
            return None
    
    # Check if file exists
    if not os.path.exists(dataset_path):
        print(f"❌ Error: {dataset_path} not found!")
        return None
    
    # Get dataset info
    dataset_size = os.path.getsize(dataset_path)
    df = pd.read_csv(dataset_path)
    
    print(f"\n📁 Using dataset: {dataset_path}")
    print(f"   File size: {dataset_size:,} bytes")
    print(f"   Total samples: {len(df)}")
    
    # Check if this is the cleaned dataset
    if 'complete_dataset_cleaned' in dataset_path:
        print(f"   ✨ Using CLEANED dataset (optimal for training)")
    
    # Check for ground_truth column
    if 'ground_truth' in df.columns:
        human_count = len(df[df['ground_truth'] == 'Human'])
        bot_count = len(df[df['ground_truth'] == 'Bot'])
        print(f"   Human samples: {human_count}")
        print(f"   Bot samples: {bot_count}")
        
        # Check balance
        ratio = bot_count / human_count if human_count > 0 else 0
        if 0.9 <= ratio <= 1.1:
            print(f"   ✅ Dataset is balanced (ratio: {ratio:.2f})")
        else:
            print(f"   ⚠️ Dataset is imbalanced (ratio: {ratio:.2f})")
    else:
        print(f"   ⚠️ No 'ground_truth' column found in dataset")
        human_count = "Unknown"
        bot_count = "Unknown"
    
    # ⏺️ MODIFIED: ONLY behavioral features (things measurable in real-time)
    # REMOVED: 'captcha_accuracy', 'image_correct'
    feature_columns = [
        'mouse_path_len',    # Length of mouse movement path
        'click_count',       # Number of clicks made
        'time_taken'         # Time spent on CAPTCHA (seconds)
    ]
    
    # Verify all features exist
    missing_features = [f for f in feature_columns if f not in df.columns]
    if missing_features:
        print(f"\n⚠️ Warning: Missing features: {missing_features}")
        print("   This dataset may have been created with different columns.")
        print("   Please regenerate dataset with: python generate_bot_samples.py")
        # Use only available features
        feature_columns = [f for f in feature_columns if f in df.columns]
    
    if not feature_columns:
        print(f"\n❌ No behavioral features found in dataset!")
        print("   Required: 'mouse_path_len', 'click_count', 'time_taken'")
        return None
    
    print(f"\n🔧 Using behavioral features for training: {feature_columns}")
    print(f"   ✅ These features are measurable in production without knowing answers!")
    
    # Check for any additional columns that might be useful
    available_cols = df.columns.tolist()
    if 'captcha_accuracy' in available_cols:
        print(f"   ℹ️  Note: 'captcha_accuracy' column available but NOT used (not available in production)")
    if 'image_correct' in available_cols:
        print(f"   ℹ️  Note: 'image_correct' column available but NOT used (not available in production)")
    
    # Prepare features (X) and labels (y)
    X = df[feature_columns]
    
    # Handle labels
    if 'ground_truth' in df.columns:
        y = df["ground_truth"].map({"Human": 1, "Bot": 0})
        if y.isna().any():
            print(f"   ⚠️ Found {y.isna().sum()} rows with invalid ground_truth values")
            y = y.fillna(0)
    elif 'decision' in df.columns:
        # If no ground_truth, use decision as proxy (less reliable)
        print(f"\n⚠️ Using 'decision' column as label proxy (less reliable)")
        y = df["decision"].map({"Human": 1, "Bot": 0, "Uncertain": 0})
        y = y.fillna(0)
    else:
        print(f"\n❌ No label column found! Need 'ground_truth' or 'decision'")
        return None
    
    print(f"\n📊 Feature matrix shape: {X.shape}")
    print(f"   Label distribution: {y.value_counts().to_dict()}")
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Data split:")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train Random Forest
    print("\n🚀 Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    print(f"\n🎯 Model Performance on Test Set:")
    print(f"   Accuracy: {accuracy:.2%}")
    print(f"   Precision: {precision:.2%}")
    print(f"   Recall: {recall:.2%}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n📈 Feature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"   {row['feature']}: {row['importance']:.3f}")
    
    # Get next version number
    version = get_next_model_version()
    
    # Prepare metadata
    metadata = {
        "version": version,
        "training_timestamp": datetime.now().isoformat(),
        "dataset_path": dataset_path,
        "dataset_name": os.path.basename(dataset_path),
        "dataset_samples": len(df),
        "human_samples": human_count if human_count != "Unknown" else None,
        "bot_samples": bot_count if bot_count != "Unknown" else None,
        "is_cleaned_dataset": "cleaned" in dataset_path.lower(),
        "feature_columns": feature_columns,
        "feature_type": "behavioral_only",  # ⏺️ NEW: Indicates this model uses only behavioral features
        "excluded_features": ["captcha_accuracy", "image_correct"],  # ⏺️ NEW: Track what was excluded
        "test_accuracy": float(accuracy),
        "test_precision": float(precision),
        "test_recall": float(recall),
        "feature_importance": feature_importance.to_dict('records'),
        "model_params": {
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42
        },
        "notes": "Trained with ONLY behavioral features (mouse_path_len, click_count, time_taken) - CAPTCHA performance metrics excluded because they're not available in production"
    }
    
    # Save model with versioning
    model_path, saved_version = save_model_with_version(model, feature_columns, version, metadata)

    # Additional test-only report. Existing full-dataset evaluation below is retained.
    save_heldout_report(
        model, X_train, X_test, y_train, y_test,
        y_pred, saved_version, dataset_path
    )
    
    # Evaluate on full dataset
    print("\n" + "="*60)
    print("📊 FULL DATASET EVALUATION")
    print("="*60)
    y_pred_full = model.predict(X)
    full_accuracy = accuracy_score(y, y_pred_full)
    cm = confusion_matrix(y, y_pred_full)
    
    print(f"   Full Dataset Accuracy: {full_accuracy:.2%}")
    print(f"\n   Confusion Matrix:")
    print(f"   True Negatives (Bot→Bot): {cm[0][0]}")
    print(f"   False Positives (Bot→Human): {cm[0][1]}")
    print(f"   False Negatives (Human→Bot): {cm[1][0]}")
    print(f"   True Positives (Human→Human): {cm[1][1]}")
    
    # Calculate additional metrics
    if len(cm) > 1:
        far = cm[0][1] / (cm[0][0] + cm[0][1]) if (cm[0][0] + cm[0][1]) > 0 else 0
        frr = cm[1][0] / (cm[1][0] + cm[1][1]) if (cm[1][0] + cm[1][1]) > 0 else 0
        print(f"\n   Security Metrics:")
        print(f"   False Acceptance Rate (FAR): {far:.2%}")
        print(f"   False Rejection Rate (FRR): {frr:.2%}")
    
    log_event(f"Model training completed. Version: {version}, Accuracy: {accuracy:.2%}, Features: behavioral-only")
    
    print("\n" + "="*60)
    print(f"✅ TRAINING COMPLETE! Model Version: {saved_version}")
    print(f"📁 Saved to: {model_path}")
    print(f"📊 Features used: {', '.join(feature_columns)}")
    print(f"   (CAPTCHA performance metrics EXCLUDED - production ready!)")
    if "cleaned" in dataset_path.lower():
        print(f"✨ Trained on CLEANED dataset for optimal performance")
    print("="*60)
    
    # Show version history
    print_version_history()
    
    return model, version

def print_version_history():
    """
    Display all trained model versions
    """
    models_dir = "models"
    if not os.path.exists(models_dir):
        return
    
    model_files = glob.glob(os.path.join(models_dir, "random_forest_model_v*.pkl"))
    
    if not model_files:
        print("\n📂 No previous models found.")
        return
    
    print("\n" + "="*70)
    print("📚 MODEL VERSION HISTORY")
    print("="*70)
    
    versions_info = []
    for model_path in model_files:
        filename = os.path.basename(model_path)
        try:
            version = int(filename.split('_v')[1].split('.')[0])
            mod_time = os.path.getmtime(model_path)
            size = os.path.getsize(model_path)
            
            # Try to load metadata
            metadata_path = os.path.join(models_dir, f"model_metadata_v{version}.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                accuracy = metadata.get('test_accuracy', 'N/A')
                samples = metadata.get('dataset_samples', 'N/A')
                timestamp = metadata.get('training_timestamp', 'Unknown')[:19]
                is_cleaned = metadata.get('is_cleaned_dataset', False)
                feature_type = metadata.get('feature_type', 'unknown')
            else:
                accuracy = 'N/A'
                samples = 'N/A'
                timestamp = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
                is_cleaned = False
                feature_type = 'unknown'
            
            versions_info.append({
                'version': version,
                'timestamp': timestamp,
                'accuracy': accuracy,
                'samples': samples,
                'size': size,
                'cleaned': is_cleaned,
                'feature_type': feature_type
            })
        except:
            continue
    
    # Sort by version
    versions_info.sort(key=lambda x: x['version'])
    
    print(f"\n{'Version':<10} {'Date':<20} {'Accuracy':<12} {'Samples':<10} {'Size':<10} {'Type':<15} {'Cleaned':<8}")
    print("-" * 85)
    for info in versions_info:
        size_kb = info['size'] / 1024
        accuracy_str = f"{info['accuracy']:.2%}" if isinstance(info['accuracy'], float) else str(info['accuracy'])
        cleaned_mark = "✅" if info['cleaned'] else "❌"
        type_display = "Behavioral" if info['feature_type'] == 'behavioral_only' else "Mixed"
        print(f"v{info['version']:<8} {info['timestamp']:<20} {accuracy_str:<12} {info['samples']:<10} {size_kb:.1f}KB   {type_display:<15} {cleaned_mark}")
    
    print("="*70)
    print("\n📌 'Behavioral' = trained with ONLY mouse_path_len, click_count, time_taken")
    print("   'Mixed' = older models that also used captcha_accuracy & image_correct")

def load_specific_version(version):
    """
    Load a specific model version
    """
    models_dir = "models"
    model_path = os.path.join(models_dir, f"random_forest_model_v{version}.pkl")
    features_path = os.path.join(models_dir, f"feature_columns_v{version}.txt")
    
    if not os.path.exists(model_path):
        print(f"❌ Model version {version} not found")
        return None, None
    
    model = joblib.load(model_path)
    
    if os.path.exists(features_path):
        with open(features_path, 'r') as f:
            feature_columns = [line.strip() for line in f.readlines()]
    else:
        # Default to behavioral features
        feature_columns = ['mouse_path_len', 'click_count', 'time_taken']
    
    print(f"✅ Loaded model version {version}")
    print(f"   Features: {feature_columns}")
    return model, feature_columns

def load_model():
    """
    Load the latest model (for compatibility with existing code)
    """
    return load_latest_model()[:2]  # Returns (model, feature_columns)

def predict_with_model(features_dict, model, feature_columns):
    """
    Make prediction using trained model
    
    Args:
        features_dict: Dictionary from extract_features()
        model: Trained RandomForest model
        feature_columns: List of expected feature names
    
    Returns:
        prediction: 1 for Human, 0 for Bot
        probability: Confidence score
    """
    # ⏺️ MODIFIED: Build feature vector for behavioral-only model
    input_vector = []
    for col in feature_columns:
        if col == 'mouse_path_len':
            # Use directly from features
            input_vector.append(features_dict.get('mouse_path_len', 0))
        elif col == 'click_count':
            input_vector.append(features_dict.get('click_count', 0))
        elif col == 'time_taken':
            input_vector.append(features_dict.get('time_taken', 0))
        else:
            # For any other features, try to get them
            input_vector.append(features_dict.get(col, 0))
    
    # Reshape for prediction
    import numpy as np
    X = np.array(input_vector).reshape(1, -1)
    
    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    
    return prediction, probability

def compare_models():
    """
    Compare performance across all trained models
    """
    models_dir = "models"
    if not os.path.exists(models_dir):
        print("❌ No models directory found")
        return
    
    metadata_files = glob.glob(os.path.join(models_dir, "model_metadata_v*.json"))
    
    if not metadata_files:
        print("❌ No model metadata found")
        return
    
    print("\n" + "="*80)
    print("📊 MODEL PERFORMANCE COMPARISON")
    print("="*80)
    
    comparisons = []
    for meta_path in metadata_files:
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        # Safely get metrics with defaults
        accuracy = metadata.get('test_accuracy')
        precision = metadata.get('test_precision')
        recall = metadata.get('test_recall')
        feature_type = metadata.get('feature_type', 'mixed')
        
        comparisons.append({
            'version': metadata.get('version', '?'),
            'timestamp': metadata.get('training_timestamp', 'Unknown')[:19],
            'samples': metadata.get('dataset_samples', 'N/A'),
            'dataset': metadata.get('dataset_name', 'Unknown'),
            'cleaned': metadata.get('is_cleaned_dataset', False),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'feature_type': feature_type
        })
    
    # Sort by version
    comparisons.sort(key=lambda x: x['version'] if isinstance(x['version'], int) else 0)
    
    print(f"\n{'Ver':<6} {'Date':<20} {'Samples':<10} {'Type':<12} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'Dataset':<25}")
    print("-" * 95)
    
    for c in comparisons:
        dataset_short = c['dataset'][:23] if len(c['dataset']) > 23 else c['dataset']
        cleaned_mark = "✨" if c['cleaned'] else "  "
        
        # Handle None or non-numeric values for metrics
        acc_str = f"{c['accuracy']:.2%}" if isinstance(c['accuracy'], (int, float)) else "N/A"
        prec_str = f"{c['precision']:.2%}" if isinstance(c['precision'], (int, float)) else "N/A"
        rec_str = f"{c['recall']:.2%}" if isinstance(c['recall'], (int, float)) else "N/A"
        
        type_str = "Behavioral" if c['feature_type'] == 'behavioral_only' else "Mixed"
        
        print(f"v{c['version']:<4} {c['timestamp']:<20} {c['samples']:<10} {type_str:<12} {acc_str:<8} {prec_str:<8} {rec_str:<8} {dataset_short:<25} {cleaned_mark}")
    
    print("="*80)
    print("\n📌 'Behavioral' = trained with ONLY mouse_path_len, click_count, time_taken")
    print("   'Mixed' = older models that also used captcha_accuracy & image_correct")
    print("   ✨ = Trained on cleaned dataset")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Random Forest model with versioning (Behavioral features only)')
    parser.add_argument('--dataset', type=str, help='Path to dataset CSV file')
    parser.add_argument('--compare', action='store_true', help='Compare all trained models')
    parser.add_argument('--history', action='store_true', help='Show version history')
    parser.add_argument('--load', type=int, help='Load specific model version')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🔧 IMBC CAPTCHA MODEL TRAINER")
    print("="*60)
    print("⚠️ This trainer uses ONLY behavioral features:")
    print("   - mouse_path_len")
    print("   - click_count") 
    print("   - time_taken")
    print("   (CAPTCHA performance metrics are excluded - production ready!)")
    print("="*60)
    
    if args.compare:
        compare_models()
    elif args.history:
        print_version_history()
    elif args.load:
        model, features = load_specific_version(args.load)
        if model:
            print(f"✅ Successfully loaded model version {args.load}")
    else:
        train_model(args.dataset)
