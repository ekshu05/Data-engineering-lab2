import pandas as pd
import matplotlib.pyplot as plt

def analyze(processed_file="data_warehouse/processed_sales_data.csv"):
    df = pd.read_csv(processed_file)

    # Group by product to get revenue
    revenue = df.groupby("product_id")["total_revenue"].sum().reset_index().sort_values(by="total_revenue", ascending=False)

    # Top 5 products
    top5 = revenue.head(5)

    # Average sentiment score for these products
    sentiment = df.groupby("product_id")["sentiment_score"].mean().reset_index()
    top5 = pd.merge(top5, sentiment, on="product_id", how="left")

    print("\nTop 5 Products by Revenue with Sentiment:")
    print(top5)

    # Visualization
    plt.figure(figsize=(8,5))
    plt.bar(top5["product_id"], top5["total_revenue"], color="skyblue")
    for i, val in enumerate(top5["total_revenue"]):
        plt.text(i, val, f"{val:.2f}", ha="center", va="bottom")
    plt.title("Top 5 Products by Revenue")
    plt.xlabel("Product ID")
    plt.ylabel("Total Revenue")
    plt.show()

if __name__ == "__main__":
    analyze()
