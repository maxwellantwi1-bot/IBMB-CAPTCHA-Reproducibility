# evaluate_thesis_dataset.py - Place in project root
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

def evaluate_complete_dataset(csv_path="datasets/complete_dataset_cleaned.csv"):
    """
    Comprehensive evaluation of your balanced dataset
    """
    print("\n📊 EVALUATING COMPLETE DATASET")
    print("="*60)
    
    if not os.path.exists(csv_path):
        print(f"❌ Dataset not found: {csv_path}")
        print("\nPlease run generate_bot_samples.py first!")
        return None
    
    # Load data
    df = pd.read_csv(csv_path)
    
    print(f"\n📁 Dataset loaded:")
    print(f"   Total samples: {len(df)}")
    print(f"   Human samples: {len(df[df['ground_truth'] == 'Human'])}")
    print(f"   Bot samples: {len(df[df['ground_truth'] == 'Bot'])}")
    
    # Prepare for evaluation
    y_true = (df['ground_truth'] == 'Human').astype(int)
    y_pred = (df['decision'] == 'Human').astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    tn, fp, fn, tp = cm.ravel()
    
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    print(f"\n🎯 SYSTEM PERFORMANCE METRICS:")
    print(f"   Accuracy: {accuracy:.2%}")
    print(f"   Precision: {precision:.2%}")
    print(f"   Recall: {recall:.2%}")
    print(f"   FAR (False Acceptance Rate - Security Risk): {far:.2%}")
    print(f"   FRR (False Rejection Rate - Usability Issue): {frr:.2%}")
    
    print(f"\n📊 CONFUSION MATRIX:")
    print(f"   True Positives (Humans correct): {tp}")
    print(f"   True Negatives (Bots correct): {tn}")
    print(f"   False Positives (Bots passed as Human): {fp}")
    print(f"   False Negatives (Humans rejected as Bot): {fn}")
    
    # Score distribution
    human_scores = df[df['ground_truth'] == 'Human']['final_score']
    bot_scores = df[df['ground_truth'] == 'Bot']['final_score']
    
    print(f"\n📈 SCORE DISTRIBUTION:")
    print(f"   Human scores - Mean: {human_scores.mean():.3f}, Std: {human_scores.std():.3f}")
    print(f"   Bot scores - Mean: {bot_scores.mean():.3f}, Std: {bot_scores.std():.3f}")
    print(f"   Min Human score: {human_scores.min():.3f}")
    print(f"   Max Bot score: {bot_scores.max():.3f}")
    
    # Statistical test
    try:
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(human_scores, bot_scores)
        print(f"\n🔬 Statistical Significance:")
        print(f"   T-test p-value: {p_value:.6f}")
        if p_value < 0.05:
            print(f"   ✅ Significant difference between human and bot behavior (p < 0.05)")
        else:
            print(f"   ⚠️ No significant difference detected")
    except:
        print(f"\n⚠️ Scipy not installed. Install with: pip install scipy")
    
    # Create visualizations
    create_visualizations(cm, human_scores, bot_scores)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'far': far,
        'frr': frr,
        'confusion_matrix': cm,
        'human_count': len(df[df['ground_truth'] == 'Human']),
        'bot_count': len(df[df['ground_truth'] == 'Bot'])
    }

def create_visualizations(cm, human_scores, bot_scores):
    """Create thesis-ready visualizations"""
    
    # Confusion matrix heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Bot', 'Predicted Human'],
                yticklabels=['Actual Bot', 'Actual Human'])
    plt.title('Confusion Matrix - IMBC CAPTCHA System')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix_thesis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Confusion matrix saved: confusion_matrix_thesis.png")
    
    # Score distribution plot
    plt.figure(figsize=(10, 6))
    plt.hist(human_scores, alpha=0.7, label=f'Humans (n={len(human_scores)})', 
             bins=20, color='green', edgecolor='black')
    plt.hist(bot_scores, alpha=0.7, label=f'Bots (n={len(bot_scores)})', 
             bins=20, color='red', edgecolor='black')
    plt.axvline(x=0.55, color='blue', linestyle='--', linewidth=2, label='Human Threshold (0.55)')
    plt.axvline(x=0.4, color='orange', linestyle='--', linewidth=2, label='Bot Threshold (0.4)')
    plt.xlabel('Final Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Score Distribution: Humans vs Bots', fontsize=14)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('score_distribution_thesis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Score distribution saved: score_distribution_thesis.png")

def generate_thesis_table(results):
    """
    Generate formatted LaTeX table for thesis
    """
    print("\n" + "="*60)
    print("📋 LATEX TABLE FOR THESIS (Copy this into your document)")
    print("="*60)
    
    print("\n\\begin{table}[h]")
    print("\\centering")
    print("\\caption{IMBC CAPTCHA System Performance Metrics}")
    print("\\begin{tabular}{|l|c|}")
    print("\\hline")
    print("\\textbf{Metric} & \\textbf{Value} \\\\")
    print("\\hline")
    print(f"Total Samples & {results['human_count'] + results['bot_count']} \\\\")
    print(f"Human Samples & {results['human_count']} \\\\")
    print(f"Bot Samples & {results['bot_count']} \\\\")
    print("\\hline")
    print(f"Accuracy & {results['accuracy']:.2%} \\\\")
    print(f"Precision & {results['precision']:.2%} \\\\")
    print(f"Recall & {results['recall']:.2%} \\\\")
    print("\\hline")
    print(f"FAR (False Acceptance Rate) & {results['far']:.2%} \\\\")
    print(f"FRR (False Rejection Rate) & {results['frr']:.2%} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\label{tab:performance}")
    print("\\end{table}")

if __name__ == "__main__":
    results = evaluate_complete_dataset()
    
    if results:
        generate_thesis_table(results)
        
        print("\n" + "="*60)
        print("✅ Evaluation complete! Files created:")
        print("   - confusion_matrix_thesis.png")
        print("   - score_distribution_thesis.png")
        print("\n📝 These images are ready for your thesis document.")
        print("="*60)
