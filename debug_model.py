import joblib

model = joblib.load('models/best_model_CatBoost.pkl')
print('Model type:', type(model))
print('Has _estimator_type:', hasattr(model, '_estimator_type'))

if hasattr(model, '_estimator_type'):
    print('_estimator_type:', model._estimator_type)

print('\nCalibrated classifiers:', len(model.calibrated_classifiers_))
estimator = model.calibrated_classifiers_[0].estimator
print('Pipeline steps:', list(estimator.named_steps.keys()))

actual_model = estimator.named_steps['model']
print('Actual model type:', type(actual_model))
print('Actual model _estimator_type:', getattr(actual_model, '_estimator_type', 'NOT SET'))
