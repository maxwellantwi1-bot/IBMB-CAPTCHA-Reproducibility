"""Clean a combined human and bot dataset."""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=Path("datasets/complete_dataset_3064.csv"))
parser.add_argument("--output", type=Path, default=Path("datasets/complete_dataset_cleaned.csv"))
args = parser.parse_args()
input_file = args.input
output_file = args.output

if not input_file.is_file():
    parser.error(f"Input CSV not found: {input_file}")
if input_file.resolve() == output_file.resolve():
    parser.error("Choose a separate output path to preserve the original dataset.")

print(f"📁 Loading dataset: {input_file}")
df = pd.read_csv(input_file)

print(f"\n📊 Original dataset shape: {df.shape}")
print(f"   Original columns: {list(df.columns)}")

# Columns to remove
columns_to_remove = ['click_interval_ms', 'avg_speed', 'bot_strategy']

# Check which columns actually exist in the dataframe
existing_columns_to_remove = [col for col in columns_to_remove if col in df.columns]
missing_columns = [col for col in columns_to_remove if col not in df.columns]

if missing_columns:
    print(f"\n⚠️  Warning: These columns were not found: {missing_columns}")

if existing_columns_to_remove:
    print(f"\n🗑️  Removing columns: {existing_columns_to_remove}")
    df = df.drop(columns=existing_columns_to_remove)
else:
    print(f"\n✅ No columns to remove (all specified columns already missing)")

# Remove score1 column if it exists (for consistency with your original script)
if 'score1' in df.columns:
    print(f"🗑️  Also removing 'score1' column")
    df = df.drop('score1', axis=1)

# Fill any remaining empty cells (if any)
if 'captcha_accuracy' in df.columns:
    df['captcha_accuracy'] = df['captcha_accuracy'].fillna(0)
if 'image_correct' in df.columns:
    df['image_correct'] = df['image_correct'].fillna(1)
if 'mouse_path_len' in df.columns:
    df['mouse_path_len'] = df['mouse_path_len'].fillna(df['mouse_path_len'].median())
if 'click_count' in df.columns:
    df['click_count'] = df['click_count'].fillna(df['click_count'].median())
if 'time_taken' in df.columns:
    df['time_taken'] = df['time_taken'].fillna(df['time_taken'].median())

# Save cleaned dataset
df.to_csv(output_file, index=False)

print(f"\n✅ Cleaned dataset saved!")
print(f"   File: {output_file}")
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")

# Show class distribution
if 'ground_truth' in df.columns:
    human_count = len(df[df['ground_truth'] == 'Human'])
    bot_count = len(df[df['ground_truth'] == 'Bot'])
    print(f"\n📊 Dataset composition:")
    print(f"   Human samples: {human_count}")
    print(f"   Bot samples: {bot_count}")
    print(f"   Total: {human_count + bot_count}")
    if human_count:
        print(f"   Human:Bot ratio: 1:{bot_count/human_count:.2f}")

print(f"\n🎯 Next step: Use this cleaned dataset for training")
print(f'   python model_trainer.py --dataset "{output_file}"')
