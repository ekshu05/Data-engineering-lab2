import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

def classify_vip(processed_file="data_warehouse/processed_sales_data.csv", output_file="data_warehouse/enriched_sales_data.csv"):
    df = pd.read_csv(processed_file)

    # Aggregate per customer
    customer_stats = df.groupby("customer_id").agg(
        total_purchase=("total_revenue", "sum"),
        purchase_frequency=("sale_id", "count"),
        avg_transaction=("total_revenue", "mean")
    ).reset_index()

    # Scale features
    scaler = StandardScaler()
    features = scaler.fit_transform(customer_stats[["total_purchase", "purchase_frequency", "avg_transaction"]])

    # KMeans clustering (VIP classification)
    kmeans = KMeans(n_clusters=2, random_state=42)
    customer_stats["cluster"] = kmeans.fit_predict(features)

    # Assume cluster with higher total purchase = VIP
    cluster_means = customer_stats.groupby("cluster")["total_purchase"].mean()
    vip_cluster = cluster_means.idxmax()
    customer_stats["VIP"] = customer_stats["cluster"].apply(lambda x: 1 if x == vip_cluster else 0)

    # Merge back into sales dataset
    enriched = pd.merge(df, customer_stats[["customer_id", "VIP"]], on="customer_id", how="left")

    # Save (Reverse ETL)
    os.makedirs("data_warehouse", exist_ok=True)
    enriched.to_csv(output_file, index=False)
    print(f"Enriched data with VIP status saved to {output_file}")

if __name__ == "__main__":
    classify_vip()

