import numpy as np
import pandas as pd


def _sample_categorical(rng, choices, probs, size):
    return rng.choice(choices, p=probs, size=size)


def _random_datetimes(rng, n, start="2024-01-01", end="2024-12-31"):
    start_ts = pd.Timestamp(start).value // 10**9
    end_ts = pd.Timestamp(end).value // 10**9
    secs = rng.integers(start_ts, end_ts, size=n)
    return pd.to_datetime(secs, unit="s")


def generate_kathmandu_young_male_dataset(
    n_rows: int = 300_000,
    random_state: int = 42,
    date_start: str = "2024-01-01",
    date_end: str = "2024-12-31",
    max_addons: int = 3,
) -> pd.DataFrame:
    """
    Synthetic behavioural dataset for young male consumers (18-30) in KATHMANDU ONLY.
    
    Demographics: 
    - Age: 18-30 years
    - Location: Kathmandu only
    - Gender: Male
    
    Adjusted for young urban consumer behavior patterns.
    """
    rng = np.random.default_rng(random_state)

    # ---------------------------
    # Core entities
    # ---------------------------
    customer_ids = rng.integers(1, int(n_rows * 0.4), size=n_rows)

    # Visit time (for proper sequences)
    visit_datetime = _random_datetimes(rng, n_rows, start=date_start, end=date_end)

    # ---------------------------
    # Customer-level attributes (KATHMANDU YOUNG ADULTS 18-30)
    # ---------------------------
    age = rng.integers(18, 31, size=n_rows)  # 18-30 inclusive

    # Young Kathmandu demographics: more middle-income, students/early career
    income_level = _sample_categorical(
        rng, ["Low", "Middle", "High"], [0.30, 0.55, 0.15], n_rows
    )
    
    # ALL Kathmandu
    store_region = np.full(n_rows, "Kathmandu", dtype=object)
    
    # Young people tend to shop more on weekends
    visit_day_type = np.where(
        pd.Series(visit_datetime).dt.dayofweek.values >= 5, "Weekend", "Weekday"
    )

    hour = pd.Series(visit_datetime).dt.hour.values
    time_of_day = np.where(hour < 12, "Morning", np.where(hour < 17, "Afternoon", "Evening"))

    # Festivals relevant to young Kathmandu shoppers
    festival_season = _sample_categorical(
        rng, ["None", "Dashain", "Tihar", "NewYear", "OtherFest"], [0.60, 0.15, 0.12, 0.06, 0.07], n_rows
    )
    
    # Young urban shoppers: more digital payments
    payment_method = _sample_categorical(
        rng, ["Cash", "Card", "eSewa", "Khalti", "Fonepay"], [0.20, 0.25, 0.30, 0.15, 0.10], n_rows
    )

    # ---------------------------
    # Psychology traits (0..1) - ADJUSTED FOR YOUNG CONSUMERS
    # ---------------------------
    # Young people: higher novelty preference, more deal-prone, more social influence
    novelty_pref = np.clip(rng.normal(0.65, 0.18, n_rows), 0, 1)  # Higher for youth
    anchoring_sens = np.clip(rng.normal(0.58, 0.20, n_rows), 0, 1)
    choice_paralysis = np.clip(rng.normal(0.52, 0.20, n_rows), 0, 1)
    deal_proneness = np.clip(rng.normal(0.65, 0.20, n_rows), 0, 1)  # More price-sensitive
    social_influence = np.clip(rng.normal(0.60, 0.22, n_rows), 0, 1)  # More influenced by reviews/trends
    time_pressure = np.clip(rng.normal(0.55, 0.20, n_rows), 0, 1)
    brand_loyalty = np.clip(rng.normal(0.35, 0.22, n_rows), 0, 1)  # Less brand loyal

    # ---------------------------
    # Product / shelf attributes - ADJUSTED FOR YOUNG PREFERENCES
    # ---------------------------
    # Young consumers: more smartphones, headphones, gaming
    product_category = _sample_categorical(
        rng,
        ["Smartphone", "Laptop", "TV", "Headphones", "Gaming", "Appliance"],
        [0.38, 0.24, 0.10, 0.16, 0.10, 0.02],  # Less TV/Appliance, more phones/headphones
        n_rows,
    )
    
    # Young shoppers: more budget/mid-range, less premium
    brand_tier = _sample_categorical(
        rng, ["Budget", "MidRange", "Premium"], [0.45, 0.40, 0.15], n_rows
    )

    # Price model (vectorized for speed)
    price_level = np.empty(n_rows, dtype=int)
    for i, (cat, tier) in enumerate(zip(product_category, brand_tier)):
        if cat == "Smartphone":
            mu, sd = (18000, 3000) if tier == "Budget" else (35000, 5000) if tier == "MidRange" else (70000, 15000)
        elif cat == "Laptop":
            mu, sd = (45000, 8000) if tier == "Budget" else (80000, 12000) if tier == "MidRange" else (140000, 25000)
        elif cat == "TV":
            mu, sd = (25000, 5000) if tier == "Budget" else (55000, 8000) if tier == "MidRange" else (105000, 20000)
        elif cat == "Headphones":
            mu, sd = (2500, 600) if tier == "Budget" else (6000, 1200) if tier == "MidRange" else (15000, 3000)
        elif cat == "Gaming":
            mu, sd = (40000, 7000) if tier == "Budget" else (90000, 15000) if tier == "MidRange" else (170000, 30000)
        else:
            mu, sd = (7000, 1200) if tier == "Budget" else (16000, 2500) if tier == "MidRange" else (35000, 6000)
        price_level[i] = int(max(1500, rng.normal(mu, sd)))

    discount_pct = np.clip(rng.normal(12, 8, n_rows), 0, 40).round(1)
    is_new_arrival = rng.binomial(1, 0.30, n_rows)  # More interest in new products
    is_featured_display = rng.binomial(1, 0.30, n_rows)

    shelf_zone = _sample_categorical(
        rng, ["Entrance", "CenterHotspot", "BackWall", "SideAisle", "CashCounter"],
        [0.15, 0.30, 0.25, 0.20, 0.10],
        n_rows
    )
    eye_level_display = rng.binomial(1, 0.55, n_rows)
    choice_set_size = rng.integers(4, 31, size=n_rows)

    anchor_price = (price_level * rng.uniform(1.1, 1.6, n_rows)).round().astype(int)
    relative_price_to_anchor = (price_level / anchor_price).round(3)

    time_spent_section_sec = np.clip(rng.normal(450, 200, n_rows), 120, 1800).astype(int)  # Less time
    num_products_viewed = np.clip((time_spent_section_sec / rng.normal(80, 20, n_rows)).astype(int), 1, 35)

    # ---------------------------
    # "Psychology stimuli" exposures
    # ---------------------------
    anchor_shown = rng.binomial(1, 0.60, n_rows)
    scarcity_cue = rng.binomial(1, 0.35, n_rows)  # More scarcity marketing to youth
    social_proof = rng.binomial(1, 0.45, n_rows)  # More social proof shown
    bundle_offer = rng.binomial(1, 0.30, n_rows)  # More bundling
    emi_available = rng.binomial(1, 0.50, n_rows)  # More EMI options for youth

    # ---------------------------
    # Purchase decision model (probability) - ADJUSTED FOR YOUNG CONSUMERS
    # ---------------------------
    base_prob = np.full(n_rows, 0.22)  # Slightly higher base for engaged youth

    base_prob += np.where(product_category == "Smartphone", 0.06, 0.0)
    base_prob += np.where(product_category == "Headphones", 0.04, 0.0)  # Popular with youth
    base_prob += np.where(product_category == "Gaming", 0.03, 0.0)

    base_prob += np.where(income_level == "High", 0.06, 0.0)
    base_prob += np.where(income_level == "Middle", 0.03, 0.0)

    festival_boost = np.where(np.isin(festival_season, ["Dashain", "Tihar", "NewYear"]), 0.10, 0.0)
    base_prob += festival_boost

    # Novelty effect (stronger for youth)
    base_prob += is_new_arrival * (novelty_pref * 0.15)

    # Anchoring & discount effects
    discount_factor = (discount_pct / 100.0)
    relative_anchor_factor = (1 - (price_level / anchor_price))
    anchoring_effect = (
        anchor_shown * anchoring_sens * np.clip(relative_anchor_factor, -0.3, 0.5) * 0.45
        + deal_proneness * discount_factor * 0.40  # More discount sensitive
    )
    base_prob += anchoring_effect

    # Choice paralysis
    optimal_band = ((choice_set_size >= 8) & (choice_set_size <= 14)).astype(int)
    base_prob += optimal_band * (1 - choice_paralysis) * 0.05
    base_prob -= choice_paralysis * np.clip((choice_set_size - 14) / 25.0, 0, 1) * 0.10

    # Layout
    base_prob += np.where(shelf_zone == "CenterHotspot", 0.05, 0.0)
    base_prob += np.where(shelf_zone == "Entrance", 0.03, 0.0)
    base_prob += np.where(shelf_zone == "BackWall", -0.03, 0.0)
    base_prob += eye_level_display * 0.04
    base_prob += is_featured_display * 0.03

    # Time spent / viewed
    base_prob += np.clip((time_spent_section_sec - 300) / 2000.0, -0.05, 0.07)
    base_prob += np.clip((num_products_viewed - 5) / 40.0, -0.05, 0.05)

    # Social + scarcity cues (stronger effect on youth)
    base_prob += social_proof * social_influence * 0.08  # Stronger
    base_prob += scarcity_cue * time_pressure * 0.06  # Stronger

    # EMI effect (important for young buyers with limited budgets)
    expensive_mask = np.isin(product_category, ["Laptop", "TV", "Gaming", "Smartphone"])
    base_prob += (emi_available * expensive_mask) * 0.05

    purchase_prob = np.clip(base_prob, 0.01, 0.90)
    purchase_made = rng.binomial(1, purchase_prob)

    basket_value = np.where(
        purchase_made == 1,
        (price_level * rng.uniform(0.9, 1.3, n_rows)).round().astype(int),
        0,
    )

    # ---------------------------
    # SKU catalog
    # ---------------------------
    primary_skus = {
        ("Smartphone","Budget"): ["Redmi_A", "Samsung_M", "Realme_C"],
        ("Smartphone","MidRange"): ["Redmi_Note", "Samsung_A", "OnePlus_Nord"],
        ("Smartphone","Premium"): ["iPhone_Pro", "Samsung_S", "Pixel_Pro"],
        ("Laptop","Budget"): ["Acer_Aspire", "Lenovo_IdeaPad", "HP_15"],
        ("Laptop","MidRange"): ["Dell_Inspiron", "Lenovo_Legion", "HP_Pavilion"],
        ("Laptop","Premium"): ["MacBook_Pro", "Dell_XPS", "Razer_Blade"],
        ("TV","Budget"): ["Xiaomi_TV", "TCL_TV", "CG_TV"],
        ("TV","MidRange"): ["Samsung_TV", "LG_TV", "Sony_TV_Mid"],
        ("TV","Premium"): ["Sony_OLED", "LG_OLED", "Samsung_QLED"],
        ("Headphones","Budget"): ["Boat_Bass", "JBL_100", "Ultima_Buds"],
        ("Headphones","MidRange"): ["JBL_Tune", "Sony_WF", "Anker_Soundcore"],
        ("Headphones","Premium"): ["Sony_WH", "Bose_QC", "AirPods_Pro"],
        ("Gaming","Budget"): ["PS4_Used", "Xbox_S", "Entry_GPU"],
        ("Gaming","MidRange"): ["PS5", "Xbox_X", "RTX_Mid"],
        ("Gaming","Premium"): ["RTX_High", "Sim_Rig", "HighEnd_PC"],
        ("Appliance","Budget"): ["Mixer_Basic", "Kettle", "Iron_Box"],
        ("Appliance","MidRange"): ["Microwave", "Mixer_Pro", "Vacuum"],
        ("Appliance","Premium"): ["Washer", "Fridge", "AC_Inverter"],
    }

    addons_pool = {
        "Smartphone": ["Phone_Case", "Screen_Guard", "Charger", "Power_Bank", "Earbuds"],
        "Laptop": ["Mouse", "Laptop_Bag", "Keyboard", "USB_Hub", "Cooling_Pad"],
        "TV": ["HDMI_Cable", "Soundbar", "Wall_Mount", "Streaming_Stick"],
        "Headphones": ["Carry_Case", "Audio_Cable", "DAC_Adapter"],
        "Gaming": ["Gaming_Mouse", "Headset", "Controller", "Mousepad", "Keyboard_RGB"],
        "Appliance": ["Warranty_Ext", "Voltage_Stabilizer", "Cleaning_Kit"],
    }

    primary_sku = np.full(n_rows, "None", dtype=object)
    for cat in ["Smartphone","Laptop","TV","Headphones","Gaming","Appliance"]:
        for tier in ["Budget","MidRange","Premium"]:
            m = (product_category == cat) & (brand_tier == tier) & (purchase_made == 1)
            if m.any():
                primary_sku[m] = rng.choice(primary_skus[(cat, tier)], size=m.sum())

    # ---------------------------
    # Add-on generation
    # ---------------------------
    addon_base = 0.12  # Young shoppers more likely to add accessories
    addon_prob = (
        addon_base
        + bundle_offer * (0.10 + deal_proneness * 0.14)
        + social_proof * social_influence * 0.06
        - choice_paralysis * 0.08
    )
    addon_prob = np.clip(addon_prob, 0.02, 0.70)

    addon_count = np.zeros(n_rows, dtype=int)
    purchased_idx = np.where(purchase_made == 1)[0]
    if purchased_idx.size > 0:
        p = addon_prob[purchased_idx]
        lam = np.clip(0.7 + 2.2 * p, 0.2, max_addons)
        addon_count[purchased_idx] = np.minimum(rng.poisson(lam), max_addons)

    basket_items = np.full(n_rows, "", dtype=object)
    basket_size = np.zeros(n_rows, dtype=int)

    for i in purchased_idx:
        items = [primary_sku[i]]
        pool = addons_pool[product_category[i]]
        k = addon_count[i]
        if k > 0:
            weights = np.linspace(1.3, 0.7, num=len(pool))
            weights = weights / weights.sum()
            chosen = rng.choice(pool, size=k, replace=False if k <= len(pool) else True, p=weights)
            items.extend(list(chosen))
        basket_items[i] = "|".join(items)
        basket_size[i] = len(items)

    primary_item_bought = np.where(purchase_made == 1, product_category, "None")

    # ---------------------------
    # Build DF
    # ---------------------------
    df = pd.DataFrame(
        {
            "transaction_id": np.arange(1, n_rows + 1),
            "customer_id": customer_ids,
            "visit_datetime": visit_datetime,
            "gender": "Male",
            "age": age,
            "income_level": income_level,
            "store_region": store_region,
            "visit_day_type": visit_day_type,
            "time_of_day": time_of_day,
            "festival_season": festival_season,
            "payment_method": payment_method,

            "product_category": product_category,
            "brand_tier": brand_tier,
            "price_level": price_level,
            "discount_pct": discount_pct,
            "is_new_arrival": is_new_arrival,
            "is_featured_display": is_featured_display,
            "shelf_zone": shelf_zone,
            "eye_level_display": eye_level_display,
            "choice_set_size": choice_set_size,
            "anchor_price": anchor_price,
            "relative_price_to_anchor": relative_price_to_anchor,
            "time_spent_section_sec": time_spent_section_sec,
            "num_products_viewed": num_products_viewed,

            "novelty_preference": np.round(novelty_pref, 3),
            "anchoring_sensitivity": np.round(anchoring_sens, 3),
            "choice_paralysis_sensitivity": np.round(choice_paralysis, 3),
            "deal_proneness": np.round(deal_proneness, 3),
            "social_influence_sensitivity": np.round(social_influence, 3),
            "time_pressure_sensitivity": np.round(time_pressure, 3),
            "brand_loyalty": np.round(brand_loyalty, 3),

            "anchor_shown": anchor_shown,
            "scarcity_cue": scarcity_cue,
            "social_proof": social_proof,
            "bundle_offer": bundle_offer,
            "emi_available": emi_available,

            "purchase_prob_simulated": np.round(purchase_prob, 3),
            "purchase_made": purchase_made,
            "basket_value": basket_value,
            "primary_item_bought": primary_item_bought,

            "primary_sku": primary_sku,
            "addon_count": addon_count,
            "basket_size": basket_size,
            "basket_items": basket_items,
        }
    )

    # Sort + assign visit_id and session_id
    df = df.sort_values(["customer_id", "visit_datetime", "transaction_id"]).reset_index(drop=True)
    df["visit_id"] = df.groupby("customer_id").cumcount() + 1

    dt = df.groupby("customer_id")["visit_datetime"].diff()
    new_session = (dt.isna()) | (dt > pd.Timedelta(hours=2))
    df["session_id"] = new_session.groupby(df["customer_id"]).cumsum().astype(int)

    return df


if __name__ == "__main__":
    N_ROWS = 100_000
    df = generate_kathmandu_young_male_dataset(n_rows=N_ROWS, random_state=42)
    df.to_csv("data/raw/kathmandu_young_male_electronics.csv", index=False)
    
    print(f"✓ Saved {N_ROWS} rows to data/raw/kathmandu_young_male_electronics.csv")
    print(f"\nDataset Summary:")
    print(f"  Age Range: {df['age'].min()}-{df['age'].max()} years")
    print(f"  Location: {df['store_region'].unique()[0]} only")
    print(f"  Gender: {df['gender'].unique()[0]}")
    print(f"  Unique Customers: {df['customer_id'].nunique():,}")
    print(f"  Purchase Rate: {df['purchase_made'].mean():.1%}")
    print(f"\nTop Product Categories:")
    print(df['product_category'].value_counts(normalize=True).head().to_string())