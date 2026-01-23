"""
Behavioral Feature Importance Analysis
========================================

Analyzes the contribution of behavioral psychology features using SHAP values
from the proposed framework (CatBoost model with behavioral features).

Output: Feature importance rankings and contribution percentages
"""

import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Configuration
MODEL_PATH = "models/best_model_CatBoost.pkl"
PROCESSED_PATH = "data/processed/model_ready.csv"
OUTPUT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Behavioral features
BEHAVIORAL_FEATURES = [
    'novelty_preference',
    'anchoring_sensitivity',
    'choice_paralysis_sensitivity',
    'relative_price_to_anchor'
]

def load_model_and_data():
    """Load the trained model and test data."""
    print("📥 Loading trained CatBoost model...")
    model = joblib.load(MODEL_PATH)
    
    print("📥 Loading dataset...")
    df = pd.read_csv(PROCESSED_PATH)
    
    # Prepare data (same as training)
    target = "purchase_made"
    drop_cols = ["basket_value", "primary_item_bought", "purchase_prob_simulated"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    
    X = df.drop(columns=[target])
    y = df[target]
    
    # Split to get test set (same random state as training)
    _, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"   Test set size: {len(X_test):,} samples")
    print(f"   Total features: {len(X_test.columns)}\n")
    
    return model, X_test

def calculate_shap_importance(model, X_test, sample_size=500):
    """Calculate SHAP values for feature importance."""
    print(f"🔬 Calculating SHAP values (using {sample_size} samples for efficiency)...")
    
    # Sample for computational efficiency
    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=42)
    
    # Transform data through the pipeline
    print("   Transforming data through preprocessing pipeline...")
    X_transformed = model.named_steps['preprocess'].transform(X_sample)
    
    # Get feature names after one-hot encoding
    cat_features = X_sample.select_dtypes(include="object").columns.tolist()
    num_features = X_sample.select_dtypes(exclude="object").columns.tolist()
    
    # Get one-hot encoded feature names
    if hasattr(model.named_steps['preprocess'].named_transformers_['cat'], 'get_feature_names_out'):
        cat_feature_names = model.named_steps['preprocess'].named_transformers_['cat'].get_feature_names_out(cat_features).tolist()
    else:
        cat_feature_names = []
    
    feature_names = cat_feature_names + num_features
    
    # Create DataFrame with transformed features
    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)
    
    # Get the calibrated model's base estimator
    base_model = model.named_steps['model']
    
    print("   Computing SHAP values...")
    # Use TreeExplainer for tree-based models
    explainer = shap.TreeExplainer(base_model, X_transformed_df)
    shap_values = explainer.shap_values(X_transformed_df)
    
    # For binary classification, take the positive class SHAP values
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    print("   ✅ SHAP calculation complete\n")
    
    return shap_values, feature_names, X_transformed_df

def analyze_behavioral_contribution(shap_values, feature_names):
    """Analyze contribution of behavioral features."""
    print("=" * 70)
    print("📊 BEHAVIORAL FEATURE CONTRIBUTION ANALYSIS")
    print("=" * 70)
    
    # Calculate mean absolute SHAP values for each feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    
    importance_df['rank'] = range(1, len(importance_df) + 1)
    importance_df['pct_of_total'] = (importance_df['mean_abs_shap'] / importance_df['mean_abs_shap'].sum()) * 100
    
    # Identify behavioral features (in transformed feature space)
    importance_df['is_behavioral'] = importance_df['feature'].apply(
        lambda x: any(bf in x for bf in BEHAVIORAL_FEATURES)
    )
    
    # Separate behavioral and conventional features
    behavioral_importance = importance_df[importance_df['is_behavioral']]
    conventional_importance = importance_df[~importance_df['is_behavioral']]
    
    # Summary statistics
    total_importance = importance_df['mean_abs_shap'].sum()
    behavioral_contribution = behavioral_importance['mean_abs_shap'].sum()
    behavioral_pct = (behavioral_contribution / total_importance) * 100
    
    print(f"\n📈 Summary Statistics:")
    print(f"   Total features (after encoding): {len(feature_names)}")
    print(f"   Behavioral feature columns: {len(behavioral_importance)}")
    print(f"   Conventional feature columns: {len(conventional_importance)}")
    print(f"\n   Total predictive contribution: {total_importance:.4f}")
    print(f"   Behavioral contribution:        {behavioral_contribution:.4f} ({behavioral_pct:.2f}%)")
    print(f"   Conventional contribution:      {total_importance - behavioral_contribution:.4f} ({100-behavioral_pct:.2f}%)")
    
    print(f"\n🏆 Top 10 Features Overall:")
    top_10 = importance_df.head(10)
    for idx, row in top_10.iterrows():
        marker = "🔵" if row['is_behavioral'] else "⚪"
        print(f"   {marker} #{row['rank']:2d}: {row['feature']:40s} | SHAP: {row['mean_abs_shap']:.4f} ({row['pct_of_total']:.2f}%)")
    
    print(f"\n🧠 Behavioral Features Ranking:")
    for idx, row in behavioral_importance.head(10).iterrows():
        print(f"   #{row['rank']:2d}: {row['feature']:40s} | SHAP: {row['mean_abs_shap']:.4f} ({row['pct_of_total']:.2f}%)")
    
    # Export results
    csv_path = os.path.join(OUTPUT_DIR, "behavioral_feature_contribution.csv")
    importance_df.to_csv(csv_path, index=False)
    print(f"\n💾 Full feature importance saved: {csv_path}")
    
    # Create visualization
    create_comparison_chart(behavioral_contribution, total_importance - behavioral_contribution)
    
    return importance_df, behavioral_pct

def create_comparison_chart(behavioral_contrib, conventional_contrib):
    """Create bar chart comparing behavioral vs conventional feature contribution."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    categories = ['Conventional\nFeatures', 'Behavioral\nFeatures']
    values = [conventional_contrib, behavioral_contrib]
    colors = ['#94a3b8', '#3b82f6']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        pct = (height / sum(values)) * 100
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Total Contribution (Mean |SHAP|)', fontsize=12, fontweight='bold')
    ax.set_title('Behavioral vs. Conventional Feature Contribution\n(SHAP Value Analysis)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max(values) * 1.2)
    
    plt.tight_layout()
    
    chart_path = os.path.join(OUTPUT_DIR, "figures", "behavioral_vs_conventional_shap.png")
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"💾 Comparison chart saved: {chart_path}")
    plt.close()

def main():
    """Main execution."""
    print("\n" + "=" * 70)
    print("BEHAVIORAL FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70 + "\n")
    
    # Load model and data
    model, X_test = load_model_and_data()
    
    # Calculate SHAP values
    shap_values, feature_names, X_transformed = calculate_shap_importance(model, X_test)
    
    # Analyze behavioral contribution
    importance_df, behavioral_pct = analyze_behavioral_contribution(shap_values, feature_names)
    
    print("\n" + "=" * 70)
    print("✅ FEATURE IMPORTANCE ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\n🎯 KEY FINDING: Behavioral features contribute ~{behavioral_pct:.1f}% of total predictive power")
    print()

if __name__ == "__main__":
    main()
