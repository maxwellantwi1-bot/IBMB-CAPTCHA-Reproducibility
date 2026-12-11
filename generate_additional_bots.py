# generate_additional_bots.py - Fixed version
import pandas as pd
import numpy as np
import os
import random
from datetime import datetime

def add_realistic_noise(bot_sample):
    """
    Add noise to bot samples to make them less perfectly distinguishable
    """
    # Add random variation to scores
    if 'final_score' in bot_sample:
        # Add ±15% noise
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

class IncrementalBotGenerator:
    """
    Generate additional bot samples to match new human data
    """
    
    def __init__(self, human_csv_path, bot_csv_path=None):
        self.human_csv_path = human_csv_path
        self.bot_csv_path = bot_csv_path
        self.human_df = None
        self.bot_df = None
        self.human_stats = {}  # Initialize empty dict
        self.new_bot_samples = []
        
    def load_data(self):
        """Load human and existing bot data"""
        print("\n📂 Loading datasets...")
        
        # Load human data
        self.human_df = pd.read_csv(self.human_csv_path)
        print(f"   ✅ Human data loaded: {len(self.human_df)} samples")
        print(f"   📋 Columns: {list(self.human_df.columns)}")
        
        # Load existing bot data if available
        if self.bot_csv_path and os.path.exists(self.bot_csv_path):
            self.bot_df = pd.read_csv(self.bot_csv_path)
            print(f"   ✅ Existing bot data loaded: {len(self.bot_df)} samples")
        else:
            print(f"   ℹ️  No existing bot data found. Will create from scratch.")
            self.bot_df = pd.DataFrame()
        
        return len(self.human_df), len(self.bot_df)
    
    def analyze_human_behavior(self):
        """Analyze human behavioral patterns"""
        print("\n📊 Analyzing human behavior patterns...")
        
        # Check if human_df is loaded
        if self.human_df is None:
            print("   ❌ Human data not loaded! Call load_data() first.")
            return None
        
        # Get human statistics with fallbacks
        self.human_stats = {
            'avg_time': self.human_df['time_taken'].mean() if 'time_taken' in self.human_df.columns else 8,
            'std_time': self.human_df['time_taken'].std() if 'time_taken' in self.human_df.columns else 3,
            'avg_clicks': self.human_df['click_count'].mean() if 'click_count' in self.human_df.columns else 6,
            'std_clicks': self.human_df['click_count'].std() if 'click_count' in self.human_df.columns else 2,
            'avg_score': self.human_df['final_score'].mean() if 'final_score' in self.human_df.columns else 0.65,
            'avg_accuracy': self.human_df['captcha_accuracy'].mean() if 'captcha_accuracy' in self.human_df.columns else 0.85
        }
        
        print(f"   ⏱️  Average time: {self.human_stats['avg_time']:.2f} ± {self.human_stats['std_time']:.2f} sec")
        print(f"   🖱️  Average clicks: {self.human_stats['avg_clicks']:.1f} ± {self.human_stats['std_clicks']:.1f}")
        print(f"   📊 Average score: {self.human_stats['avg_score']:.3f}")
        
        return self.human_stats
    
    def generate_human_like_mouse_path(self):
        """Generate mouse path that looks human, not mechanical"""
        # Humans have variable speed and curved paths
        path_length = random.randint(50, 200)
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
        """Generate click times with human-like intervals"""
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
    
    def generate_bot_behavior(self):
        """Generate a single bot interaction sample"""
        
        # Time taken - faster than humans (30-50% of human time)
        human_avg_time = self.human_stats.get('avg_time', 8)
        human_std_time = self.human_stats.get('std_time', 2)
        
        time_taken = random.gauss(human_avg_time * random.uniform(0.3, 0.5), human_std_time * 0.3)
        time_taken = max(1.0, min(time_taken, human_avg_time * 0.8))
        
        # Click count - slightly fewer than humans
        human_avg_clicks = self.human_stats.get('avg_clicks', 6)
        human_std_clicks = self.human_stats.get('std_clicks', 1.5)
        
        click_count = int(random.gauss(human_avg_clicks * 0.6, human_std_clicks * 0.4))
        click_count = max(2, min(click_count, 10))
        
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
        
        # Calculate click interval
        if len(click_times) > 1:
            intervals = [click_times[i+1] - click_times[i] for i in range(len(click_times)-1)]
            click_interval_ms = int(np.mean(intervals)) if intervals else 400
        else:
            click_interval_ms = 400
        
        # Bot accuracy (usually poor, with occasional lucky attempts)
        human_acc_mean = self.human_stats.get('avg_accuracy', 0.85)
        
        if random.random() < 0.1:  # 10% lucky attempts
            captcha_accuracy = random.gauss(human_acc_mean * 0.8, 0.15)
            image_correct = 1 if captcha_accuracy > 0.7 else 0
        else:
            captcha_accuracy = random.gauss(human_acc_mean * 0.4, 0.2)
            image_correct = 0
        
        captcha_accuracy = max(0, min(1, captcha_accuracy))
        
        # Calculate score based on bot behavior
        speed_score = min(avg_speed / 25, 1)
        click_score = min(click_interval_ms / 2000, 1)
        time_score = min(time_taken / 10, 1)
        click_count_score = min(click_count / 7, 1)
        
        final_score = (
            0.35 * speed_score +
            0.25 * click_score +
            0.20 * time_score +
            0.20 * click_count_score
        )
        
        if not image_correct:
            final_score *= random.uniform(0.4, 0.7)
        
        # Decision based on thresholds
        if final_score >= 0.55:
            decision = "Human"
        elif final_score >= 0.4:
            decision = "Uncertain"
        else:
            decision = "Bot"
        
        bot_sample = {
            'time_taken': round(time_taken, 2),
            'click_count': click_count,
            'click_interval_ms': click_interval_ms,
            'mouse_path_len': mouse_path_len,
            'avg_speed': round(avg_speed, 2),
            'captcha_accuracy': round(captcha_accuracy, 4),
            'image_correct': image_correct,
            'final_score': round(final_score, 4),
            'decision': decision,
            'bot_strategy': random.choice(['bezier_curve', 'human_like', 'pattern_with_noise'])
        }
        
        # Add realistic noise
        bot_sample = add_realistic_noise(bot_sample)
        
        return bot_sample
    
    def generate_additional_bots(self):
        """Generate only the additional bot samples needed"""
        human_count = len(self.human_df)
        existing_count = len(self.bot_df) if self.bot_df is not None else 0
        
        new_needed = human_count - existing_count
        
        if new_needed < 0:
            print(f"\n⚠️  More bot samples ({existing_count}) than human samples ({human_count})")
            print(f"   Truncating bot samples to {human_count}")
            self.bot_df = self.bot_df.head(human_count)
            new_needed = 0
        elif new_needed == 0:
            print(f"\n✅ Perfect balance! {human_count} humans, {existing_count} bots")
        else:
            print(f"\n🤖 Generating {new_needed} additional bot samples (with realistic noise)...")
            print(f"   Existing bots: {existing_count}")
            print(f"   Target: {human_count} bots")
            print("="*50)
            
            new_samples = []
            for i in range(new_needed):
                sample = self.generate_bot_behavior()
                new_samples.append(sample)
                
                if (i + 1) % 100 == 0 or (i + 1) == new_needed:
                    print(f"   Generated {i+1}/{new_needed} samples")
            
            # Convert to DataFrame
            new_bot_df = pd.DataFrame(new_samples)
            
            # Add ground_truth column
            new_bot_df['ground_truth'] = 'Bot'
            
            # Combine with existing bots
            if self.bot_df is not None and len(self.bot_df) > 0:
                self.bot_df = pd.concat([self.bot_df, new_bot_df], ignore_index=True)
            else:
                self.bot_df = new_bot_df
            
            print(f"\n✅ Total bot samples: {len(self.bot_df)} ({existing_count} existing + {new_needed} new)")
            print(f"🎲 Noise applied: ±15% score variation, 20% sophisticated bots")
        
        return len(self.bot_df)
    
    def save_bot_dataset(self):
        """Save the bot dataset"""
        os.makedirs("datasets", exist_ok=True)
        
        human_count = len(self.human_df)
        bot_filename = f"bot_dataset_{human_count}.csv"
        bot_path = os.path.join("datasets", bot_filename)
        
        self.bot_df.to_csv(bot_path, index=False)
        print(f"\n📁 Bot dataset saved: {bot_path}")
        
        # Create backup
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join("datasets", f"bot_dataset_backup_{timestamp}_{human_count}.csv")
        self.bot_df.to_csv(backup_path, index=False)
        print(f"📁 Backup saved: {backup_path}")
        
        return bot_path
    
    def create_balanced_dataset(self):
        """Create a balanced dataset with human and bot samples"""
        print("\n" + "="*50)
        print("🔄 CREATING BALANCED DATASET")
        print("="*50)
        
        # Prepare human data - add ground_truth column if not present
        human_with_label = self.human_df.copy()
        if 'ground_truth' not in human_with_label.columns:
            human_with_label['ground_truth'] = 'Human'
        
        # Prepare bot data (already has ground_truth)
        bot_with_label = self.bot_df.copy()
        if 'ground_truth' not in bot_with_label.columns:
            bot_with_label['ground_truth'] = 'Bot'
        
        print(f"   📝 Human samples: {len(human_with_label)}")
        print(f"   🤖 Bot samples: {len(bot_with_label)}")
        
        # Combine datasets
        combined_df = pd.concat([human_with_label, bot_with_label], ignore_index=True)
        
        # Shuffle
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Save combined dataset
        total_count = len(combined_df)
        output_path = os.path.join("datasets", f"complete_dataset_{total_count}.csv")
        combined_df.to_csv(output_path, index=False)
        
        print(f"\n✅ Balanced dataset created: {output_path}")
        print(f"   Total samples: {total_count}")
        print(f"   Human samples: {len(human_with_label)}")
        print(f"   Bot samples: {len(bot_with_label)}")
        
        return output_path
    
    def generate_report(self):
        """Generate detailed report"""
        print("\n" + "="*60)
        print("📊 BOT GENERATION REPORT")
        print("="*60)
        
        # Bot performance metrics
        if self.bot_df is not None and len(self.bot_df) > 0:
            bot_correct = sum(self.bot_df['decision'] == 'Bot')
            false_accept = sum(self.bot_df['decision'] == 'Human')
            uncertain = sum(self.bot_df['decision'] == 'Uncertain')
            
            print(f"\n🎯 Bot Detection Metrics:")
            print(f"   Total bot samples: {len(self.bot_df)}")
            print(f"   ✅ Correctly rejected: {bot_correct} ({bot_correct/len(self.bot_df)*100:.1f}%)")
            print(f"   ⚠️  False acceptances: {false_accept} ({false_accept/len(self.bot_df)*100:.1f}%)")
            print(f"   ➡️  Uncertain: {uncertain} ({uncertain/len(self.bot_df)*100:.1f}%)")
            
            print(f"\n🤖 Bot Strategy Distribution:")
            if 'bot_strategy' in self.bot_df.columns:
                strategy_counts = self.bot_df['bot_strategy'].value_counts()
                for strategy, count in strategy_counts.items():
                    print(f"   {strategy}: {count} ({count/len(self.bot_df)*100:.1f}%)")
            
            print(f"\n⏱️  Bot Behavior:")
            print(f"   Average time: {self.bot_df['time_taken'].mean():.2f} seconds")
            print(f"   Average clicks: {self.bot_df['click_count'].mean():.1f}")
            print(f"   Average score: {self.bot_df['final_score'].mean():.3f}")
        
        # Human comparison
        print(f"\n👤 Human Behavior (for comparison):")
        print(f"   Average time: {self.human_df['time_taken'].mean():.2f} seconds")
        print(f"   Average clicks: {self.human_df['click_count'].mean():.1f}")
        print(f"   Average score: {self.human_df['final_score'].mean():.3f}")

def find_human_dataset():
    """Find human dataset in datasets folder"""
    print("\n🔍 Looking for human dataset...")
    print("="*50)
    
    datasets_folder = "datasets"
    
    if not os.path.exists(datasets_folder):
        print(f"❌ Folder 'datasets' not found")
        return None
    
    # Find CSV files (excluding bot and complete)
    csv_files = []
    for f in os.listdir(datasets_folder):
        if f.endswith('.csv'):
            if 'bot' not in f.lower() and 'complete' not in f.lower() and 'backup' not in f.lower():
                csv_files.append(f)
    
    if not csv_files:
        print(f"❌ No human dataset found in {datasets_folder}")
        return None
    
    print(f"\n📁 Found {len(csv_files)} candidate(s):")
    for i, file in enumerate(csv_files, 1):
        filepath = os.path.join(datasets_folder, file)
        try:
            df = pd.read_csv(filepath)
            # Try to count human samples
            if 'ground_truth' in df.columns:
                human_count = len(df[df['ground_truth'] == 'Human'])
            else:
                human_count = len(df)
            print(f"   {i}. {file} ({human_count} human samples)")
        except:
            print(f"   {i}. {file}")
    
    if len(csv_files) == 1:
        selected = csv_files[0]
        print(f"\n✅ Auto-selected: {selected}")
    else:
        choice = input(f"\nSelect file (1-{len(csv_files)}): ")
        try:
            selected = csv_files[int(choice) - 1]
        except:
            print("Invalid choice, using first file")
            selected = csv_files[0]
    
    return os.path.join(datasets_folder, selected)

def main():
    print("\n" + "="*70)
    print("🤖 REALISTIC BOT GENERATOR")
    print("="*70)
    
    # Find human dataset
    human_path = find_human_dataset()
    
    if not human_path:
        print("\n❌ No human dataset found. Please add your CSV file to 'datasets' folder")
        return
    
    # Load to get count
    temp_df = pd.read_csv(human_path)
    if 'ground_truth' in temp_df.columns:
        human_count = len(temp_df[temp_df['ground_truth'] == 'Human'])
    else:
        human_count = len(temp_df)
    
    print(f"\n✅ Using human dataset: {human_path}")
    print(f"   Human samples: {human_count}")
    print(f"   Will generate: {human_count} bot samples")
    print(f"   Total output: {human_count * 2} samples")
    
    # Create generator
    generator = IncrementalBotGenerator(human_path)
    
    # Load data (CRITICAL: Must be called before analyze_human_behavior)
    generator.load_data()
    
    # Analyze human behavior
    generator.analyze_human_behavior()
    
    # Generate additional bots
    generator.generate_additional_bots()
    
    # Save bot dataset
    generator.save_bot_dataset()
    
    # Create balanced dataset
    generator.create_balanced_dataset()
    
    # Generate report
    generator.generate_report()
    
    print("\n" + "="*70)
    print("✅ COMPLETE! Now run:")
    print("   1. python clean_data.py")
    print("   2. python -m modules.model_trainer")
    print("   3. python evaluate_realistic.py")
    print("="*70)

if __name__ == "__main__":
    main()
