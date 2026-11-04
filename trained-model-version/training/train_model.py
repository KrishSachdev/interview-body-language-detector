"""
Training Script for Interview Body Language Classifiers.

Trains multiple ML classifiers (Random Forest, Gradient Boosting, SVM,
Logistic Regression) on the collected feature data for each body language
metric. Evaluates using accuracy, precision, recall, F1-score, confusion
matrix, and cross-validation. Saves the best model per feature.

Usage:
    python training/train_model.py

Prerequisites:
    Run 'python training/collect_data.py' first to generate training data.
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

# Feature configuration for each body language metric
FEATURES = {
    'eye': {
        'file': 'eye_data.csv',
        'feature_cols': ['left_ear', 'right_ear', 'avg_ear'],
        'display_name': 'Eye Contact'
    },
    'shoulder': {
        'file': 'shoulder_data.csv',
        'feature_cols': ['shoulder_diff_ratio', 'nose_shoulder_ratio', 'shoulder_angle'],
        'display_name': 'Shoulder Alignment'
    },
    'head': {
        'file': 'head_data.csv',
        'feature_cols': ['nose_velocity', 'nose_offset_ratio', 'ear_diff_ratio', 'nose_y_ratio'],
        'display_name': 'Head Posture'
    },
    'hand': {
        'file': 'hand_data.csv',
        'feature_cols': ['hand_velocity', 'num_hands'],
        'display_name': 'Hand Activity'
    }
}

# Classifiers to compare
CLASSIFIERS = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}


def train_and_evaluate():
    """Train classifiers for all features and save the best models."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    results_summary = {}
    detailed_results = {}

    for feature_name, config in FEATURES.items():
        print(f"\n{'=' * 65}")
        print(f"  TRAINING: {config['display_name'].upper()}")
        print(f"{'=' * 65}")

        filepath = os.path.join(DATA_DIR, config['file'])
        if not os.path.exists(filepath):
            print(f"  [SKIP] {config['file']} not found in {DATA_DIR}")
            continue

        # Load data
        df = pd.read_csv(filepath)
        print(f"  Total samples  : {len(df)}")
        print(f"  Class 0 (bad)  : {(df['label'] == 0).sum()}")
        print(f"  Class 1 (good) : {(df['label'] == 1).sum()}")

        if len(df) < 20:
            print(f"  [SKIP] Not enough data ({len(df)} samples). Need at least 20.")
            continue

        X = df[config['feature_cols']].values
        y = df['label'].values

        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"  Train samples  : {len(X_train)}")
        print(f"  Test samples   : {len(X_test)}")

        best_model = None
        best_f1 = -1
        best_name = ""
        all_clf_results = {}

        for clf_name, clf_template in CLASSIFIERS.items():
            clf = clone(clf_template)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            # 5-fold cross-validation on full dataset
            cv_scores = cross_val_score(clone(clf_template), X_scaled, y, cv=5, scoring='f1')

            print(f"\n  >> {clf_name}:")
            print(f"     Accuracy  : {acc:.4f}")
            print(f"     Precision : {prec:.4f}")
            print(f"     Recall    : {rec:.4f}")
            print(f"     F1-Score  : {f1:.4f}")
            print(f"     CV F1     : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

            all_clf_results[clf_name] = {
                'accuracy': acc, 'precision': prec,
                'recall': rec, 'f1': f1,
                'cv_f1_mean': cv_scores.mean(), 'cv_f1_std': cv_scores.std()
            }

            if f1 > best_f1:
                best_f1 = f1
                best_model = clf
                best_name = clf_name

        # Save best model and scaler
        model_path = os.path.join(MODEL_DIR, f'{feature_name}_model.pkl')
        scaler_path = os.path.join(MODEL_DIR, f'{feature_name}_scaler.pkl')
        joblib.dump(best_model, model_path)
        joblib.dump(scaler, scaler_path)

        # Detailed evaluation of best model
        y_pred_best = best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_best)
        cr = classification_report(y_test, y_pred_best, target_names=['Bad', 'Good'])

        print(f"\n  {'-' * 50}")
        print(f"  BEST MODEL: {best_name}")
        print(f"  {'-' * 50}")
        print(f"  Confusion Matrix:")
        print(f"              Predicted")
        print(f"              Bad   Good")
        print(f"  Actual Bad  {cm[0][0]:<6}{cm[0][1]}")
        print(f"  Actual Good {cm[1][0]:<6}{cm[1][1]}")
        print(f"\n  Classification Report:\n{cr}")
        print(f"  Model saved: {model_path}")

        results_summary[feature_name] = {
            'best_model': best_name,
            'accuracy': accuracy_score(y_test, y_pred_best),
            'precision': precision_score(y_test, y_pred_best, zero_division=0),
            'recall': recall_score(y_test, y_pred_best, zero_division=0),
            'f1': best_f1
        }
        detailed_results[feature_name] = all_clf_results

    # Final Summary
    if results_summary:
        print(f"\n{'=' * 65}")
        print(f"  FINAL TRAINING SUMMARY")
        print(f"{'=' * 65}")
        print(f"  {'Feature':<20} {'Model':<25} {'Accuracy':>10} {'F1':>10}")
        print(f"  {'-' * 65}")
        for feat, res in results_summary.items():
            display = FEATURES[feat]['display_name']
            print(f"  {display:<20} {res['best_model']:<25} {res['accuracy']:>9.2%} {res['f1']:>9.4f}")

        # Calculate overall accuracy
        avg_acc = np.mean([r['accuracy'] for r in results_summary.values()])
        avg_f1 = np.mean([r['f1'] for r in results_summary.values()])
        print(f"  {'-' * 65}")
        print(f"  {'OVERALL AVERAGE':<46} {avg_acc:>9.2%} {avg_f1:>9.4f}")
        print(f"\n  All models saved to: {os.path.abspath(MODEL_DIR)}")
    else:
        print("\n[!] No models were trained. Run collect_data.py first.")

    return results_summary


if __name__ == '__main__':
    train_and_evaluate()
