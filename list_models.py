# list_models.py
import os
import glob
import json
from datetime import datetime

models_dir = "models"

print("\n" + "="*60)
print("📁 ALL TRAINED MODELS")
print("="*60)

# Find all model files
model_files = glob.glob(os.path.join(models_dir, "random_forest_model_v*.pkl"))

if not model_files:
    print("\n❌ No trained models found in 'models/' folder")
else:
    for model_path in sorted(model_files):
        filename = os.path.basename(model_path)
        version = filename.split('_v')[1].split('.')[0]
        
        # Get file info
        size = os.path.getsize(model_path)
        mod_time = datetime.fromtimestamp(os.path.getmtime(model_path))
        
        # Try to load metadata
        metadata_path = os.path.join(models_dir, f"model_metadata_v{version}.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"\n📊 Version {version}:")
            print(f"   File: {filename}")
            print(f"   Size: {size/1024:.1f} KB")
            print(f"   Created: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   Dataset samples: {metadata.get('dataset_samples', 'N/A')}")
            print(f"   Accuracy: {metadata.get('test_accuracy', 'N/A'):.2%}")
        else:
            print(f"\n📊 Version {version}:")
            print(f"   File: {filename}")
            print(f"   Size: {size/1024:.1f} KB")
            print(f"   Created: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")

print("\n" + "="*60)
print(f"📂 Location: {os.path.abspath(models_dir)}")
print("="*60)
