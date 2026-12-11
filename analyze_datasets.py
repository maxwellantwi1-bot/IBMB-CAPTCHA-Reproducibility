# analyze_datasets.py
import pandas as pd
import os

print("\n" + "="*70)
print("📊 DATASET ANALYSIS - Human vs Bot Comparison")
print("="*70)

# Check human dataset
human_path = "datasets/human_dataset.csv"
if os.path.exists(human_path):
    df_human = pd.read_csv(human_path)
    human_count = len(df_human)
    print(f"\n✅ Human Dataset: human_dataset.csv")
    print(f"   Total human interactions: {human_count}")
    print(f"   Columns: {list(df_human.columns)}")
else:
    print(f"\n❌ human_dataset.csv not found!")
    human_count = 0

# Check bot dataset
bot_path = "datasets/bot_dataset_1376.csv"
if os.path.exists(bot_path):
    df_bot = pd.read_csv(bot_path)
    bot_count = len(df_bot)
    print(f"\n✅ Bot Dataset: bot_dataset_1376.csv")
    print(f"   Total bot interactions: {bot_count}")
    print(f"   Columns: {list(df_bot.columns)}")
else:
    print(f"\n❌ bot_dataset_1376.csv not found!")
    bot_count = 0

# Compare
print("\n" + "="*70)
print("📊 COMPARISON RESULTS")
print("="*70)

if human_count > 0 and bot_count > 0:
    print(f"\nHuman samples: {human_count}")
    print(f"Bot samples: {bot_count}")
    print(f"Difference: {abs(human_count - bot_count)}")
    
    if human_count > bot_count:
        need_to_generate = human_count - bot_count
        print(f"\n⚠️ Need to generate {need_to_generate} MORE bot samples to balance")
        print(f"   Target: {human_count} total bot samples")
    elif bot_count > human_count:
        need_to_generate = 0
        print(f"\n✅ Bot samples already exceed human samples")
        print(f"   No new bot samples needed")
    else:
        need_to_generate = 0
        print(f"\n✅ Perfectly balanced! {human_count} vs {bot_count}")
    
    print(f"\nCurrent ratio: {bot_count/human_count:.2f}:1 (Bot:Human)")
    
    # Save the count for later use
    with open("datasets/balance_info.txt", "w") as f:
        f.write(f"human_count={human_count}\n")
        f.write(f"bot_count={bot_count}\n")
        f.write(f"need_to_generate={need_to_generate}\n")
    
    print(f"\n📁 Balance info saved to: datasets/balance_info.txt")
    
else:
    print("\n❌ Cannot compare - one or both datasets missing")

print("\n" + "="*70)
