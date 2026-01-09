from src.engine.product_recommendation_engine import RetailAIEngine

print("Initializing engine...")
engine = RetailAIEngine()

features = {
    'discount_pct': 10,
    'choice_set_size': 14,
    'relative_price_to_anchor': 0.7,
    'novelty_preference': 0.8,
    'is_new_arrival': 1,
    'eye_level_display': 1,
    'shelf_zone': 'CenterHotspot',
    'gender': 'Male',
    'age': 30,
    'income_level': 'Middle',
    'store_region': 'Kathmandu',
    'visit_day_type': 'Weekday',
    'time_of_day': 'Morning',
    'festival_season': 'nan',
    'payment_method': 'eSewa',
    'product_category': 'Smartphone',
    'brand_tier': 'MidRange',
    'price_level': 10000,
    'is_featured_display': 1,
    'anchor_price': 15000,
    'time_spent_section_sec': 120,
    'num_products_viewed': 7,
    'anchoring_sensitivity': 0.6,
    'choice_paralysis_sensitivity': 0.5,
    'transaction_id': 1,
    'customer_id': 1
}

print("Predicting...")
prob = engine.predict_purchase(features)
print(f"Purchase probability: {prob:.4f}")
print("✅ Prediction successful!")
