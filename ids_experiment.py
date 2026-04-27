import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve
)
import warnings
import time
import os

warnings.filterwarnings('ignore')

DATASET_PATH = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
THRESHOLD = 10000
TEST_SIZE = 0.3
RANDOM_STATE = 42
N_ESTIMATORS = 100
TOP_N_FEATURES = 15

print("=" * 60)
print("  IDS Comparison: Signature-Based vs Anomaly-Based (RF)")
print("=" * 60)

df = pd.read_csv(DATASET_PATH)
df.columns = df.columns.str.strip()

print(f"\nloaded {df.shape[0]} rows, {df.shape[1]} columns")
print("\nlabel distribution:")
print(df['Label'].value_counts())

df.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
df.dropna(inplace=True)

print(f"\n{df.shape[0]} rows after cleaning")

df['is_attack'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

attack_ratio = df['is_attack'].mean() * 100
print(f"attack traffic: {attack_ratio:.1f}% of dataset")

X = df.drop(columns=['Label', 'is_attack'])
y = df['is_attack']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"\ntrain: {len(X_train)} samples | test: {len(X_test)} samples")
print(f"attack ratio in test set: {y_test.mean()*100:.1f}%")

print("\n--- Signature-Based Detection ---")
sig_preds = (X_test['Flow Packets/s'] > THRESHOLD).astype(int)
sig_proba = X_test['Flow Packets/s'] / X_test['Flow Packets/s'].max()

print(f"threshold: {THRESHOLD} packets/s")
print(f"flagged as attack: {sig_preds.sum()} / {len(sig_preds)}")
print(f"\naccuracy:  {accuracy_score(y_test, sig_preds):.4f}")
print(classification_report(y_test, sig_preds, target_names=['BENIGN', 'ATTACK']))

print("\n--- Random Forest Training ---")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=None,
    min_samples_split=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf.fit(X_train, y_train)
train_time = time.time() - t0

rf_preds = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

print(f"training done in {train_time:.2f}s")
print(f"\naccuracy:  {accuracy_score(y_test, rf_preds):.4f}")
print(classification_report(y_test, rf_preds, target_names=['BENIGN', 'ATTACK']))

def get_scores(y_true, y_pred, y_prob=None):
    scores = {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1-Score':  f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        scores['ROC-AUC'] = roc_auc_score(y_true, y_prob)
    return scores

sig_scores = get_scores(y_test, sig_preds, sig_proba.clip(0, 1))
rf_scores  = get_scores(y_test, rf_preds, rf_proba)

print("\n--- Score Summary ---")
print(f"{'Metric':<12} {'Signature':>10} {'Random Forest':>14}")
print("-" * 38)
for m in sig_scores:
    print(f"{m:<12} {sig_scores[m]:>10.4f} {rf_scores[m]:>14.4f}")

sns.set_theme(style='whitegrid', palette='muted')
fig = plt.figure(figsize=(20, 16))
fig.suptitle('IDS Performance Analysis — DDoS Dataset', fontsize=16, fontweight='bold', y=0.98)

ax1 = fig.add_subplot(2, 3, 1)
cm_sig = confusion_matrix(y_test, sig_preds)
sns.heatmap(cm_sig, annot=True, fmt='d', cmap='Reds', ax=ax1,
            xticklabels=['BENIGN', 'ATTACK'],
            yticklabels=['BENIGN', 'ATTACK'],
            linewidths=0.5)
ax1.set_title('Signature-Based\nConfusion Matrix')
ax1.set_ylabel('Actual')
ax1.set_xlabel('Predicted')

ax2 = fig.add_subplot(2, 3, 2)
cm_rf = confusion_matrix(y_test, rf_preds)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=['BENIGN', 'ATTACK'],
            yticklabels=['BENIGN', 'ATTACK'],
            linewidths=0.5)
ax2.set_title('Random Forest\nConfusion Matrix')
ax2.set_ylabel('Actual')
ax2.set_xlabel('Predicted')

ax3 = fig.add_subplot(2, 3, 3)
metrics_list = list(sig_scores.keys())
sig_vals = [sig_scores[m] for m in metrics_list]
rf_vals  = [rf_scores[m]  for m in metrics_list]
x = np.arange(len(metrics_list))
bars1 = ax3.bar(x - 0.2, sig_vals, width=0.38, label='Signature-Based', color='tomato',   alpha=0.85)
bars2 = ax3.bar(x + 0.2, rf_vals,  width=0.38, label='Random Forest',   color='steelblue', alpha=0.85)
ax3.set_xticks(x)
ax3.set_xticklabels(metrics_list, fontsize=9)
ax3.set_ylim(0, 1.15)
ax3.set_ylabel('Score')
ax3.set_title('Performance Comparison')
ax3.legend(fontsize=8)
for bar in list(bars1) + list(bars2):
    ax3.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.02,
             f'{bar.get_height():.2f}',
             ha='center', va='bottom', fontsize=8)

ax4 = fig.add_subplot(2, 3, 4)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
fpr_sig, tpr_sig, _ = roc_curve(y_test, sig_proba.clip(0, 1))
ax4.plot(fpr_rf,  tpr_rf,  color='steelblue', lw=2, label=f'Random Forest (AUC={rf_scores["ROC-AUC"]:.3f})')
ax4.plot(fpr_sig, tpr_sig, color='tomato',    lw=2, label=f'Signature-Based (AUC={sig_scores["ROC-AUC"]:.3f})')
ax4.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax4.set_xlabel('False Positive Rate')
ax4.set_ylabel('True Positive Rate')
ax4.set_title('ROC Curves')
ax4.legend(fontsize=8)

ax5 = fig.add_subplot(2, 3, 5)
importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.nlargest(TOP_N_FEATURES).sort_values()
top_features.plot(kind='barh', ax=ax5, color='steelblue', alpha=0.8)
ax5.set_title(f'Top {TOP_N_FEATURES} Feature Importances (RF)')
ax5.set_xlabel('Importance')
ax5.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))

ax6 = fig.add_subplot(2, 3, 6)
flow_benign = X_test.loc[y_test == 0, 'Flow Packets/s'].clip(0, 50000)
flow_attack = X_test.loc[y_test == 1, 'Flow Packets/s'].clip(0, 50000)
ax6.hist(flow_benign, bins=60, alpha=0.6, color='steelblue', label='BENIGN', density=True)
ax6.hist(flow_attack, bins=60, alpha=0.6, color='tomato',    label='ATTACK', density=True)
ax6.axvline(THRESHOLD, color='black', linestyle='--', lw=1.5, label=f'Threshold={THRESHOLD}')
ax6.set_xlabel('Flow Packets/s (clipped at 50k)')
ax6.set_ylabel('Density')
ax6.set_title('Signature Feature Distribution')
ax6.legend(fontsize=8)

plt.tight_layout()
plt.savefig('ids_full_analysis.png', dpi=150, bbox_inches='tight')
print("\nsaved ids_full_analysis.png")

plt.figure(figsize=(10, 6))
x = np.arange(len(metrics_list))
b1 = plt.bar(x - 0.2, sig_vals, width=0.38, label='Signature-Based', color='tomato',    alpha=0.85)
b2 = plt.bar(x + 0.2, rf_vals,  width=0.38, label='Random Forest',   color='steelblue', alpha=0.85)
plt.xticks(x, metrics_list)
plt.ylim(0, 1.15)
plt.ylabel('Score')
plt.title('Signature-Based vs Anomaly-Based IDS — Performance Comparison')
plt.legend()
for bar in list(b1) + list(b2):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.02,
             f'{bar.get_height():.2f}',
             ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('comparison_chart.png', dpi=150)
print("saved comparison_chart.png")

plt.figure(figsize=(14, 5))
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm_sig, annot=True, fmt='d', cmap='Reds', ax=axes2[0],
            xticklabels=['BENIGN', 'ATTACK'], yticklabels=['BENIGN', 'ATTACK'])
axes2[0].set_title('Signature-Based IDS\nConfusion Matrix')
axes2[0].set_ylabel('Actual')
axes2[0].set_xlabel('Predicted')
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes2[1],
            xticklabels=['BENIGN', 'ATTACK'], yticklabels=['BENIGN', 'ATTACK'])
axes2[1].set_title('Anomaly-Based IDS (Random Forest)\nConfusion Matrix')
axes2[1].set_ylabel('Actual')
axes2[1].set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150)
print("saved confusion_matrices.png")

print("\ndone!")