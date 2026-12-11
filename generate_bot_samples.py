# generate_bot_samples.py - Fixed version (handles float values)
import csv
import random
import os
import numpy as np
from datetime import datetime

def add_realistic_noise(bot_sample):
    """
    Add noise to bot samples to make them less perfectly distinguishable
    """
    # Add random variation to scores
    if 'final_score' in bot_sample:
        # Add ±15% noise (increased for more realism)
        noise = random.uniform(-0.15, 0.15)
        bot_sample['final_score'] = max(0, min(1, bot_sample['final_score'] + noise))
    
    # Sometimes make bots more human-like (harder cases)
    if random.random() < 0.20:  # 20% of bots are "sophisticated"
        bot_sample['time_taken'] = bot_sample['time_taken'] * random.uniform(1.5, 2.5)
        bot_sample['click_count'] = bot_sample['click_count'] + random.randint(1, 3)
        
        # Recalculate decision based on new score
        if bot_sample['final_score'] >= 0.55:
            bot_sample['decision'] = "Human"  # False positive
        elif bot_sample['final_score'] >= 0.4:
            bot_sample['decision'] = "Uncertain"
        else:
            bot_sample['decision'] = "Bot"
    
    return bot_sample

class RealisticBotGenerator:
    """
    Generate realistic bot behavioral data that mimics human patterns with noise
    """
    
    def __init__(self, human_csv_path):
        self.human_csv_path = human_csv_path
        self.human_stats = {}
        self.bot_samples = []
        
    def analyze_human_data(self):
        """
        Analyze human dataset to understand baseline behavior
        """
        print("\n📊 Analyzing your human dataset...")
        
        human_data = []
        with open(self.human_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                human_data.append(row)
        
        # Calculate human statistics
        times = [float(row.get('time_taken', 0)) for row in human_data if row.get('time_taken')]
        clicks = [int(row.get('click_count', 0)) for row in human_data if row.get('click_count')]
        scores = [float(row.get('final_score', 0)) for row in human_data if row.get('final_score')]
        accuracies = [float(row.get('captcha_accuracy', 0)) for row in human_data if row.get('captcha_accuracy')]
        mouse_paths = [int(row.get('mouse_path_len', 50)) for row in human_data if row.get('mouse_path_len')]
        
        self.human_stats = {
            'count': len(human_data),
            'avg_time': sum(times) / len(times) if times else 8,
            'std_time': np.std(times) if len(times) > 1 else 2,
            'min_time': min(times) if times else 3,
            'max_time': max(times) if times else 15,
            'avg_clicks': sum(clicks) / len(clicks) if clicks else 6,
            'std_clicks': np.std(clicks) if len(clicks) > 1 else 1.5,
            'avg_score': sum(scores) / len(scores) if scores else 0.65,
            'avg_accuracy': sum(accuracies) / len(accuracies) if accuracies else 0.85,
            'avg_mouse_path': int(sum(mouse_paths) / len(mouse_paths)) if mouse_paths else 80  # FIXED: Convert to int
        }
        
        print(f"   ✅ Human samples found: {self.human_stats['count']}")
        print(f"   ⏱️  Average time: {self.human_stats['avg_time']:.2f} ± {self.human_stats['std_time']:.2f} seconds")
        print(f"   🖱️  Average clicks: {self.human_stats['avg_clicks']:.1f} ± {self.human_stats['std_clicks']:.1f}")
        print(f"   📊 Average score: {self.human_stats['avg_score']:.3f}")
        print(f"   🎯 Average accuracy: {self.human_stats['avg_accuracy']:.2%}")
        print(f"   🖱️  Average mouse path length: {self.human_stats['avg_mouse_path']}")
        
        return self.human_stats
    
    def generate_human_like_mouse_path(self):
        """
        Generate mouse path that looks human, not mechanical
        """
        # FIXED: Convert to int properly
        avg_mouse_path = int(self.human_stats.get('avg_mouse_path', 80))
        min_path = max(30, int(avg_mouse_path * 0.5))
        max_path = int(avg_mouse_path * 2)
        
        path_length = random.randint(min_path, max_path)
        path = []
        
        # Start and end positions (humans don't go in straight lines)
        start_x = random.randint(100, 300)
        start_y = random.randint(100, 300)
        end_x = random.randint(400, 700)
        end_y = random.randint(200, 500)
        
        # Add curved/bezier-like movement with noise
        for i in range(path_length):
            t = i / path_length if path_length > 0 else 0
            
            # Bezier curve with random control points
            cx1 = start_x + random.randint(-50, 150)
            cy1 = start_y + random.randint(-50, 150)
            cx2 = end_x + random.randint(-150, 50)
            cy2 = end_y + random.randint(-150, 50)
            
            # Cubic bezier calculation
            x = (1-t)**3 * start_x + 3*(1-t)**2*t * cx1 + 3*(1-t)*t**2 * cx2 + t**3 * end_x
            y = (1-t)**3 * start_y + 3*(1-t)**2*t * cy1 + 3*(1-t)*t**2 * cy2 + t**3 * end_y
            
            # Add noise (humans aren't perfectly smooth)
            x += random.gauss(0, 5)
            y += random.gauss(0, 5)
            
            # Add occasional "jitter" (micro-movements)
            if random.random() < 0.1:
                x += random.gauss(0, 3)
                y += random.gauss(0, 3)
            
            path.append([int(x), int(y)])
        
        return path
    
    def generate_human_like_click_times(self, click_count):
        """
        Generate click times with human-like intervals
        """
        base_time = datetime.now().timestamp() * 1000
        click_times = []
        current_time = 0
        
        for i in range(click_count):
            # Human reaction times vary: 200-800ms with occasional longer pauses
            if i == 0:
                interval = random.gauss(500, 150)  # First click after seeing
            else:
                # Random interval with occasional longer pauses (thinking time)
                if random.random() < 0.15:  # 15% chance of longer pause
                    interval = random.gauss(1500, 500)  # Thinking pause
                else:
                    interval = random.gauss(400, 150)  # Normal click interval
            
            interval = max(100, min(interval, 3000))
            current_time += interval
            click_times.append(base_time + current_time)
        
        return click_times
    
    def generate_realistic_bot_behavior(self):
        """
        Generate bot behavior that mimics humans but with subtle differences
        """
        
        # Time taken: Bots are faster but not extremely fast (30-60% of human time)
        human_avg_time = self.human_stats.get('avg_time', 8)
        human_std_time = self.human_stats.get('std_time', 2)
        
        time_taken = random.gauss(
            human_avg_time * random.uniform(0.3, 0.6), 
            human_std_time * 0.3
        )
        time_taken = max(1.5, min(time_taken, human_avg_time * 0.9))
        
        # Click count: Similar to humans but slightly fewer
        human_avg_clicks = self.human_stats.get('avg_clicks', 6)
        human_std_clicks = self.human_stats.get('std_clicks', 1.5)
        
        click_count = int(random.gauss(human_avg_clicks * 0.7, human_std_clicks * 0.5))
        click_count = max(2, min(click_count, 12))
        
        # Generate human-like mouse path
        mouse_path = self.generate_human_like_mouse_path()
        mouse_path_len = len(mouse_path)
        
        # Generate human-like click times
        click_times = self.generate_human_like_click_times(click_count)
        
        # Calculate average speed
        if len(mouse_path) > 1:
            distances = []
            for i in range(1, len(mouse_path)):
                x1, y1 = mouse_path[i-1]
                x2, y2 = mouse_path[i]
                dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                distances.append(dist)
            avg_speed = np.mean(distances) if distances else 15
        else:
            avg_speed = random.gauss(15, 5)
        
        # CAPTCHA accuracy - bots are worse but not always terrible
        human_acc_mean = self.human_stats.get('avg_accuracy', 0.85)
        
        # Bots have lower accuracy but with overlap (creates realistic separation)
        if random.random() < 0.3:  # 30% of bots are "smart"
            captcha_accuracy = random.gauss(human_acc_mean * 0.8, 0.15)
        else:
            captcha_accuracy = random.gauss(human_acc_mean * 0.5, 0.2)
        
        captcha_accuracy = max(0, min(1, captcha_accuracy))
        image_correct = 1 if captcha_accuracy > 0.7 else 0
        
        # Calculate score using behavioral features
        speed_score = min(avg_speed / 25, 1)
        time_score = min(time_taken / 12, 1)
        click_count_score = min(click_count / 10, 1)
        
        final_score = (
            0.4 * speed_score +
            0.3 * time_score +
            0.3 * click_count_score
        )
        
        # Penalty for incorrect images (but not too harsh - creates overlap)
        if not image_correct:
            final_score *= random.uniform(0.5, 0.8)
        
        # Decision based on thresholds
        if final_score >= 0.55:
            decision = "Human"  # False positive (bot passed)
        elif final_score >= 0.4:
            decision = "Uncertain"
        else:
            decision = "Bot"  # Correct rejection
        
        # Calculate click interval (average between clicks)
        if len(click_times) > 1:
            intervals = [click_times[i+1] - click_times[i] for i in range(len(click_times)-1)]
            click_interval_ms = int(np.mean(intervals)) if intervals else 400
        else:
            click_interval_ms = 400
        
        bot_sample = {
            "score1": round(final_score, 4),
            "captcha_accuracy": round(captcha_accuracy, 4),
            "image_correct": image_correct,
            "final_score": round(final_score, 4),
            "decision": decision,
            "mouse_path_len": mouse_path_len,
            "click_count": click_count,
            "time_taken": round(time_taken, 2),
            "ground_truth": "Bot",
            "bot_strategy": random.choice(['bezier_curve', 'human_like', 'pattern_with_noise']),
            "avg_speed": round(avg_speed, 2),
            "click_interval_ms": click_interval_ms
        }
        
        # Add realistic noise to make bots less perfectly distinguishable
        bot_sample = add_realistic_noise(bot_sample)
        
        return bot_sample
    
    def generate_bot_dataset(self, target_count=None):
        """
        Generate bot samples to match human dataset size
        """
        if target_count is None:
            target_count = self.human_stats['count']
        
        print(f"\n🤖 Generating {target_count} realistic bot samples (with noise)...")
        print("="*50)
        
        for i in range(target_count):
            bot_data = self.generate_realistic_bot_behavior()
            self.bot_samples.append(bot_data)
            
            if (i + 1) % 100 == 0 or (i + 1) == target_count:
                print(f"   Generated {i+1}/{target_count} bot samples")
        
        print(f"\n✅ Generated {len(self.bot_samples)} realistic bot samples")
        print(f"   🎲 Noise applied: ±15% score variation, 20% sophisticated bots")
        return self.bot_samples
    
    def save_bot_dataset(self):
        """
        Save bot dataset to CSV in datasets folder
        """
        os.makedirs("datasets", exist_ok=True)
        bot_csv = os.path.join("datasets", f"bot_dataset_{self.human_stats['count']}.csv")
        
        keys = ["score1", "captcha_accuracy", "image_correct", "final_score", 
                "decision", "mouse_path_len", "click_count", "time_taken", 
                "ground_truth", "bot_strategy", "avg_speed", "click_interval_ms"]
        
        with open(bot_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.bot_samples)
        
        print(f"\n📁 Bot dataset saved: {bot_csv}")
        return bot_csv
    
    def merge_with_human_data(self):
        """
        Merge bot data with human data to create balanced dataset
        """
        print(f"\n📊 Merging with human data...")
        
        # Load human data
        human_samples = []
        with open(self.human_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'ground_truth' not in row:
                    row['ground_truth'] = 'Human'
                human_samples.append(row)
        
        print(f"   Human samples: {len(human_samples)}")
        print(f"   Bot samples: {len(self.bot_samples)}")
        
        # Prepare bot samples for merge (ensure consistent columns)
        bot_samples_clean = []
        for bot in self.bot_samples:
            clean_bot = {
                "score1": bot.get("score1", 0),
                "captcha_accuracy": bot.get("captcha_accuracy", 0),
                "image_correct": bot.get("image_correct", 0),
                "final_score": bot.get("final_score", 0),
                "decision": bot.get("decision", "Bot"),
                "mouse_path_len": bot.get("mouse_path_len", 50),
                "click_count": bot.get("click_count", 3),
                "time_taken": bot.get("time_taken", 2),
                "ground_truth": "Bot"
            }
            bot_samples_clean.append(clean_bot)
        
        # Combine and shuffle
        all_samples = human_samples + bot_samples_clean
        random.shuffle(all_samples)
        
        # Save combined dataset
        total = len(all_samples)
        output_csv = os.path.join("datasets", f"complete_dataset_{total}.csv")
        
        keys = ["score1", "captcha_accuracy", "image_correct", "final_score", 
                "decision", "mouse_path_len", "click_count", "time_taken", "ground_truth"]
        
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_samples)
        
        print(f"\n✅ Balanced dataset saved: {output_csv}")
        print(f"   Total samples: {len(all_samples)} ({len(human_samples)} Human + {len(self.bot_samples)} Bot)")
        
        # Calculate and show score overlap
        human_scores = [float(h.get('final_score', 0)) for h in human_samples]
        bot_scores = [float(b.get('final_score', 0)) for b in bot_samples_clean]
        
        if human_scores and bot_scores:
            overlap_percent = sum(1 for hs in human_scores if hs < max(bot_scores)) / len(human_scores) * 100
            print(f"   Score overlap: {overlap_percent:.1f}% of humans have scores below max bot score")
        
        return output_csv
    
    def generate_report(self):
        """
        Generate detailed report of bot dataset
        """
        print("\n" + "="*60)
        print("📊 REALISTIC BOT GENERATION REPORT")
        print("="*60)
        
        if not self.bot_samples:
            print("No bot samples to report.")
            return
        
        # Security metrics
        bot_correct = sum(1 for b in self.bot_samples if b.get("decision") == "Bot")
        false_accept = sum(1 for b in self.bot_samples if b.get("decision") == "Human")
        uncertain = sum(1 for b in self.bot_samples if b.get("decision") == "Uncertain")
        
        print(f"\n🎯 Security Metrics:")
        print(f"   Total bot attempts: {len(self.bot_samples)}")
        print(f"   ✅ Correctly rejected (Bot): {bot_correct} ({bot_correct/len(self.bot_samples)*100:.1f}%)")
        print(f"   ⚠️  False Acceptances (FAR): {false_accept} ({false_accept/len(self.bot_samples)*100:.1f}%)")
        print(f"   ➡️  Uncertain (escalated): {uncertain} ({uncertain/len(self.bot_samples)*100:.1f}%)")
        
        # Bot behavior statistics
        print(f"\n🤖 Bot Behavior Statistics:")
        bot_times = [b.get("time_taken", 0) for b in self.bot_samples]
        bot_clicks = [b.get("click_count", 0) for b in self.bot_samples]
        bot_scores = [b.get("final_score", 0) for b in self.bot_samples]
        bot_accuracies = [b.get("captcha_accuracy", 0) for b in self.bot_samples]
        
        print(f"   Average time: {sum(bot_times)/len(bot_times):.2f} seconds")
        print(f"   Average clicks: {sum(bot_clicks)/len(bot_clicks):.1f}")
        print(f"   Average score: {sum(bot_scores)/len(bot_scores):.3f}")
        print(f"   Average accuracy: {sum(bot_accuracies)/len(bot_accuracies):.2%}")
        
        # Human comparison
        print(f"\n👤 Human Comparison (from your data):")
        print(f"   Average time: {self.human_stats['avg_time']:.2f} seconds")
        print(f"   Average clicks: {self.human_stats['avg_clicks']:.1f}")
        print(f"   Average score: {self.human_stats['avg_score']:.3f}")
        print(f"   Average accuracy: {self.human_stats['avg_accuracy']:.2%}")

def find_human_dataset():
    """
    Automatically find human dataset in datasets folder
    """
    print("\n🔍 Looking for your human dataset in 'datasets' folder...")
    print("="*50)
    
    datasets_folder = "datasets"
    
    if not os.path.exists(datasets_folder):
        print(f"❌ Folder not found: {datasets_folder}")
        return None
    
    # Find CSV files (prefer files with 'human' in name)
    csv_files = []
    for f in os.listdir(datasets_folder):
        if f.endswith('.csv'):
            # Skip bot and complete datasets
            if 'bot' not in f.lower() and 'complete' not in f.lower() and 'backup' not in f.lower():
                csv_files.append(f)
    
    if not csv_files:
        print(f"❌ No human dataset CSV files found in {datasets_folder}")
        return None
    
    print(f"\n📁 Found {len(csv_files)} CSV file(s) in datasets/:")
    for i, file in enumerate(csv_files, 1):
        filepath = os.path.join(datasets_folder, file)
        size = os.path.getsize(filepath)
        # Try to count rows
        try:
            with open(filepath, 'r') as f:
                row_count = sum(1 for _ in f) - 1
            print(f"   {i}. {file} ({size:,} bytes, ~{row_count} rows)")
        except:
            print(f"   {i}. {file} ({size:,} bytes)")
    
    if len(csv_files) == 1:
        selected = csv_files[0]
        print(f"\n✅ Auto-selected: {selected}")
    else:
        print("\n📌 Which file contains your human data?")
        choice = input(f"Enter number (1-{len(csv_files)}): ").strip()
        try:
            selected = csv_files[int(choice) - 1]
        except:
            print("Invalid choice. Using first file.")
            selected = csv_files[0]
    
    return os.path.join(datasets_folder, selected)

def main():
    print("\n" + "="*70)
    print("🤖 REALISTIC BOT GENERATOR FOR IMBC CAPTCHA")
    print("="*70)
    print("\n📁 Your human data should be in: datasets/ folder")
    print("🎲 Realistic noise will be added to make bots indistinguishable")
    print("🤖 Bots will mimic human behavior with subtle differences")
    print("="*70)
    
    # Automatically find human dataset
    human_csv_path = find_human_dataset()
    
    if not human_csv_path:
        print("\n❌ Could not find human dataset.")
        print("\nPlease ensure your human CSV file is in the 'datasets' folder.")
        print("Example: datasets/your_human_data.csv")
        return
    
    print(f"\n✅ Using human dataset: {human_csv_path}")
    
    # Create generator
    generator = RealisticBotGenerator(human_csv_path)
    
    # Analyze human data
    generator.analyze_human_data()
    
    # Generate bot samples (match human count)
    target_count = generator.human_stats['count']
    print(f"\n🎯 Target: Generate {target_count} realistic bot samples")
    generator.generate_bot_dataset(target_count)
    
    # Save bot dataset
    generator.save_bot_dataset()
    
    # Merge with human data
    generator.merge_with_human_data()
    
    # Generate report
    generator.generate_report()
    
    print("\n" + "="*70)
    print("✅ COMPLETE! Dataset ready for training")
    print("="*70)
    print("\n📁 Files created in 'datasets' folder:")
    print(f"   1. bot_dataset_{target_count}.csv - Bot-only data (with realistic noise)")
    print(f"   2. complete_dataset_{target_count*2}.csv - Balanced dataset (Human + Bot)")
    print("\n📊 Next steps:")
    print("   1. python clean_data.py")
    print("   2. python -m modules.model_trainer")
    print("   3. python evaluate_realistic.py")
    print("="*70)

if __name__ == "__main__":
    main()
