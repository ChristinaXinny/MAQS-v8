import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# Load data
df = pd.read_csv("FNSPID_exact_2000_samples_with_finbert.csv", encoding='utf-8')

print("=" * 50)
print("FinBERT Evaluation Results")
print("=" * 50)

# Basic info
print(f"\nTotal samples: {len(df)}")
print(f"Overall accuracy: {accuracy_score(df['sentiment_label'], df['finbert_prediction']):.1%}")

# Label distribution
print("\nTrue label distribution:")
print(df['sentiment_label'].value_counts())

print("\nPredicted label distribution:")
print(df['finbert_prediction'].value_counts())

# Classification report
print("\nClassification Report:")
print(classification_report(df['sentiment_label'], df['finbert_prediction'], 
                           target_names=['positive', 'neutral', 'negative']))

# Confusion matrix
cm = confusion_matrix(df['sentiment_label'], df['finbert_prediction'], 
                      labels=['positive', 'neutral', 'negative'])
print("\nConfusion Matrix:")
print(f"{'':12} {'pos':>6} {'neu':>6} {'neg':>6}")
print(f"{'positive':<12} {cm[0][0]:>6} {cm[0][1]:>6} {cm[0][2]:>6}")
print(f"{'neutral':<12}  {cm[1][0]:>5} {cm[1][1]:>6} {cm[1][2]:>6}")
print(f"{'negative':<12}  {cm[2][0]:>5} {cm[2][1]:>6} {cm[2][2]:>6}")

# Sample output
print("\nSample predictions (first 10):")
print(df[['sentiment_label', 'finbert_prediction']].head(10))



# Set style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'DejaVu Sans'

# Create figure
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Confusion Matrix (Counts)
labels = ['positive', 'neutral', 'negative']
cm = confusion_matrix(df['sentiment_label'], df['finbert_prediction'], labels=labels)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Positive', 'Neutral', 'Negative'],
            yticklabels=['Positive', 'Neutral', 'Negative'], ax=axes[0,0])
axes[0,0].set_xlabel('Predicted Label', fontsize=11)
axes[0,0].set_ylabel('True Label', fontsize=11)
axes[0,0].set_title('Confusion Matrix (Counts)', fontsize=13)

# 2. Confusion Matrix (Normalized)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='RdYlGn', 
            xticklabels=['Positive', 'Neutral', 'Negative'],
            yticklabels=['Positive', 'Neutral', 'Negative'], ax=axes[0,1], vmin=0, vmax=1)
axes[0,1].set_xlabel('Predicted Label', fontsize=11)
axes[0,1].set_ylabel('True Label', fontsize=11)
axes[0,1].set_title('Confusion Matrix (Normalized)', fontsize=13)

# 3. Label Distribution Comparison
x = range(3)
width = 0.35
true_counts = df['sentiment_label'].value_counts()
pred_counts = df['finbert_prediction'].value_counts()
true_vals = [true_counts.get('positive',0), true_counts.get('neutral',0), true_counts.get('negative',0)]
pred_vals = [pred_counts.get('positive',0), pred_counts.get('neutral',0), pred_counts.get('negative',0)]
axes[0,2].bar([i - width/2 for i in x], true_vals, width, label='True', color='#3498db')
axes[0,2].bar([i + width/2 for i in x], pred_vals, width, label='Predicted', color='#e74c3c')
axes[0,2].set_xticks(x)
axes[0,2].set_xticklabels(['Positive', 'Neutral', 'Negative'])
axes[0,2].set_ylabel('Count', fontsize=11)
axes[0,2].set_title('Label Distribution', fontsize=13)
axes[0,2].legend()

# 4. Precision, Recall, F1 by Class
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, _ = precision_recall_fscore_support(
    df['sentiment_label'], df['finbert_prediction'], labels=labels)
x = range(3)
axes[1,0].bar([i - 0.2 for i in x], precision, 0.2, label='Precision', color='#2ecc71')
axes[1,0].bar(x, recall, 0.2, label='Recall', color='#3498db')
axes[1,0].bar([i + 0.2 for i in x], f1, 0.2, label='F1-Score', color='#e74c3c')
axes[1,0].set_xticks(x)
axes[1,0].set_xticklabels(['Positive', 'Neutral', 'Negative'])
axes[1,0].set_ylabel('Score', fontsize=11)
axes[1,0].set_title('Precision, Recall, F1 by Class', fontsize=13)
axes[1,0].set_ylim(0, 1)
axes[1,0].legend()

# 5. Accuracy Comparison with Baselines
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(df['sentiment_label'], df['finbert_prediction'])
random_baseline = 33.3
majority_baseline = max(df['sentiment_label'].value_counts(normalize=True)) * 100
methods = ['Random\nBaseline', 'Majority\nBaseline', 'FinBERT']
scores = [random_baseline, majority_baseline, accuracy*100]
colors = ['#95a5a6', '#f39c12', '#27ae60']
bars = axes[1,1].bar(methods, scores, color=colors)
axes[1,1].set_ylabel('Accuracy (%)', fontsize=11)
axes[1,1].set_title('Accuracy Comparison', fontsize=13)
axes[1,1].set_ylim(0, 100)
for bar, score in zip(bars, scores):
    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   f'{score:.1f}%', ha='center', va='bottom', fontsize=10)

# 6. Confidence Distribution (if probability columns exist)
if 'finbert_positive_prob' in df.columns:
    correct = df[df['sentiment_label'] == df['finbert_prediction']]
    wrong = df[df['sentiment_label'] != df['finbert_prediction']]
    axes[1,2].hist(correct['finbert_positive_prob'], bins=20, alpha=0.5, label='Correct', color='#2ecc71')
    axes[1,2].hist(wrong['finbert_positive_prob'], bins=20, alpha=0.5, label='Wrong', color='#e74c3c')
    axes[1,2].set_xlabel('Confidence Score', fontsize=11)
    axes[1,2].set_ylabel('Frequency', fontsize=11)
    axes[1,2].set_title('Confidence Distribution', fontsize=13)
    axes[1,2].legend()
else:
    axes[1,2].text(0.5, 0.5, 'No probability data available', 
                   ha='center', va='center', transform=axes[1,2].transAxes)
    axes[1,2].set_title('Confidence Distribution', fontsize=13)

plt.tight_layout()
plt.savefig('finbert_evaluation_plots.png', dpi=300, bbox_inches='tight')
plt.show()