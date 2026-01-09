import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import os

def run_mba():
    input_path = "data/raw/kathmandu_young_male_electronics.csv"
    if not os.path.exists(input_path):
        print(f"Error: Data file not found at {input_path}")
        return

    # Load data
    print("Loading data...")
    df = pd.read_csv(input_path)
    
    # Filter for purchases and non-empty baskets
    # basket_items column is expected to be pipe-separated string
    purchases = df[(df["purchase_made"] == 1) & (df["basket_items"].notna())]
    purchases = purchases[purchases["basket_items"] != ""]
    
    # Create list of lists for transactions
    transactions = purchases["basket_items"].astype(str).apply(lambda x: x.split("|")).tolist()
    
    print(f"Processing {len(transactions)} transactions for Market Basket Analysis...")
    
    # One-hot encode
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_trans = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Run Apriori
    print("Running Apriori algorithm...")
    # min_support=0.01 -> item must appear in 1% of transactions. 
    # Since we hardcoded some cross-sells at 30-40%, they should easily show up.
    frequent_itemsets = apriori(df_trans, min_support=0.01, use_colnames=True)
    
    print(f"Found {len(frequent_itemsets)} frequent itemsets.")
    
    if len(frequent_itemsets) == 0:
        print("No frequent itemsets found. Try lowering min_support.")
        return

    # Generate Rules
    print("Generating Association Rules...")
    # metric="lift", min_threshold=1.0 -> We want rules that are better than random chance
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.1)
    
    # Sort by Lift
    rules = rules.sort_values("lift", ascending=False)
    
    print("\nTop 10 Association Rules:")
    # Format the output for better readability
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))
    
    # Ensure reports directory exists
    os.makedirs("reports", exist_ok=True)
    
    # Save to CSV
    output_path = "reports/mba_rules.csv"
    rules.to_csv(output_path, index=False)
    print(f"\nRules saved to {output_path}")

if __name__ == "__main__":
    run_mba()
