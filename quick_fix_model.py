import joblib
import pandas as pd
import numpy as np

model_path = "models/best_model_CatBoost.pkl"
print(f"Loading model from {model_path}...")

try:
    model = joblib.load(model_path)
    
    # Patch the main model
    if hasattr(model, 'calibrated_classifiers_'):
        print("Patching CalibratedClassifierCV...")
        for calibrated_clf in model.calibrated_classifiers_:
            if hasattr(calibrated_clf, 'estimator'):
                print("  Patching estimator pipeline...")
                calibrated_clf.estimator._estimator_type = "classifier"
                # Also patch the actual model step
                if hasattr(calibrated_clf.estimator, 'named_steps'):
                    if 'model' in calibrated_clf.estimator.named_steps:
                        print("  Patching inner model step...")
                        calibrated_clf.estimator.named_steps['model']._estimator_type = "classifier"
    
    # Save back
    joblib.dump(model, model_path)
    print("✅ Model patched and saved successfully!")
    
except Exception as e:
    print(f"❌ Failed to patch model: {e}")
