# Smart Product Recommendation Engine for Retail

## Project Overview
The **RetailAI** Smart Product Recommendation Engine is a comprehensive AI-powered system designed to optimize retail product placement and understand consumer behavior. Unlike traditional recommendation systems that focus solely on "what to buy," this engine integrates **Behavioral Psychology**, **Store Layout Optimization**, and **Market Basket Analysis** to provide actionable insights for physical and digital retail environments.

This tool helps retailers answer critical questions:
- *What is the probability a customer will purchase this item?*
- *Where should this product be placed in the store (Eye-level, End-cap, etc.)?*
- *How do behavioral factors like Anchoring, Novelty Bias, and Choice Paralysis affect the decision?*
- *Which products are frequently bought together?*

## Key Features

### 1. Purchase Prediction & Placement
- **AI-Driven Probability**: Predicts the likelihood of purchase based on customer demographics, product attributes, and store context using a **CatBoost** model.
- **Smart Placement**: Recommends the optimal physical location for a product (e.g., Eye-Level Hotspot, New Arrival Section) based on predicted impact.
- **SKU Optimization**: Detects "Choice Paralysis" and suggests the optimal number of product variations (SKUs) to display to maximize conversion.

### 2. Behavioral Psychology Engine
- **Anchoring Effect**: Analyzes how "Anchor Prices" (e.g., a high-priced item next to the target item) influence perceived value.
- **Novelty Bias**: Quantifies the boost in interest for "New Arrivals" and tracks the decay of this effect over time.
- **Choice Paralysis Risk**: Calculates a risk score based on the number of available options, advising when to reduce clutter.

### 3. Explainable AI (SHAP)
- **Transparent Decisions**: Uses **SHAP (SHapley Additive exPlanations)** to break down exactly *why* a prediction was made.
- **Factor Impact**: Visualizes which features (e.g., Discount %, Visit Time, Age) drive the purchase decision the most.

### 4. Market Basket Analysis (MBA)
- **Co-occurrence Heatmaps**: Visualizes which products are frequently bought together.
- **Association Rules**: Identifies strong "Lift" relationships to define cross-selling strategies.
- **Real-Time Recommender**: Suggests add-on products instantly based on the current contents of a customer's cart or basket.

### 5. Interactive Dashboard
A full-featured **Streamlit** dashboard allows stakeholders to:
- Configure customer and product scenarios dynamically.
- Visualize impact curves (e.g., "What happens if I increase the discount to 15%?").
- Generate real-time reports and visual insights.

## Tools & Technologies Used

### Core Frameworks
- **Python 3.9+**: The core programming language.
- **Streamlit**: For the interactive web-based dashboard application.
- **Pandas & NumPy**: For efficient data manipulation and numerical analysis.

### Machine Learning & AI
- **CatBoost**: The primary Gradient Boosting model used for high-accuracy purchase predictions.
- **Scikit-Learn**: Used for data preprocessing (Pipelines, Scalers) and auxiliary tools.
- **SHAP**: For model explainability and feature importance analysis.

### Visualization & Reporting
- **Plotly Express & Graph Objects**: For generating interactive, publication-quality charts and heatmaps.
- **Matplotlib & Seaborn**: Used for static reporting charts.

### Project Structure

```bash
Thesis final 2.0/
├── data/                   # Dataset directory
├── models/                 # Saved ML models (CatBoost)
├── reports/                # Generated reports and SHAP plots
├── src/                    # Source code
│   ├── app.py              # Main Streamlit Dashboard application
│   ├── engine/             # Core Recommendation & Logic Engines
│   ├── explainability/     # SHAP analysis scripts
│   ├── modeling/           # Model training scripts
│   └── utils/              # Utility helper functions
└── requirements.txt        # Project dependencies
```

## Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone <repository_url>
   cd "Thesis final 2.0"
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Dashboard
To launch the interactive RetailAI interface:

```bash
streamlit run src/app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Training the Model
If you need to retrain the underlying models specific to new data:

```bash
python src/modeling/train_models.py
```

### Running SHAP Analysis
To regenerate SHAP explanation plots and feature rankings:

```bash
python src/explainability/shap_analysis.py
```
