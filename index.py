import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import random
import os

# ======================================================
# STEP 1: Load dataset
# ======================================================
def load_dataset(file_path=None):
    if file_path and os.path.exists(file_path):
        print(f"Loading dataset from: {file_path}")
        df = pd.read_excel(file_path)
    else:
        print("⚠️ No Excel file found, generating synthetic demo dataset...")
        np.random.seed(42)
        customers = [f"U{i}" for i in range(1, 51)]
        foods = [
            "Pizza", "Burger", "Pasta", "Biryani", "Sandwich",
            "Salad", "Tacos", "Sushi", "Steak", "Soup",
            "Shawarma", "Kebab", "Fried Chicken", "Curry", "Noodles"
        ]
        start_date = pd.to_datetime("2024-01-01")
        orders = []
        order_id = 1
        for day in range(365):  # 1 year of data
            date = start_date + pd.Timedelta(days=day)
            for _ in range(random.randint(5, 20)):  # random orders per day
                cust = random.choice(customers)
                food = random.choice(foods)
                qty = random.randint(1, 3)
                price = random.randint(5, 20)
                orders.append([
                    order_id, cust, date, food, qty, price, qty * price
                ])
                order_id += 1
        df = pd.DataFrame(
            orders,
            columns=[
                "OrderID", "CustomerID", "OrderDate",
                "FoodItem", "Quantity", "PricePerUnit", "TotalPrice"
            ]
        )
    return df


# ======================================================
# STEP 2: Preprocess data
# ======================================================
def preprocess(df):
    df["OrderDate"] = pd.to_datetime(df["OrderDate"])
    df = df.sort_values(["CustomerID", "OrderDate"])
    # Encode items
    food2id = {f: i for i, f in enumerate(df["FoodItem"].unique())}
    id2food = {i: f for f, i in food2id.items()}
    df["FoodID"] = df["FoodItem"].map(food2id)
    return df, food2id, id2food


# ======================================================
# STEP 3: Train-test split
# ======================================================
def train_test_split(df, test_days=60):
    cutoff = df["OrderDate"].max() - pd.Timedelta(days=test_days)
    train = df[df["OrderDate"] <= cutoff]
    test = df[df["OrderDate"] > cutoff]
    return train, test, cutoff


# ======================================================
# STEP 4a: Popularity model
# ======================================================
def build_popularity(train):
    return train["FoodID"].value_counts().index.tolist()


# ======================================================
# STEP 4b: Markov Chain model
# ======================================================
def build_markov(train):
    transitions = defaultdict(lambda: defaultdict(int))
    for user, hist in train.groupby("CustomerID"):
        items = hist["FoodID"].tolist()
        for i in range(len(items) - 1):
            transitions[items[i]][items[i + 1]] += 1
    markov_model = {}
    for i, nexts in transitions.items():
        total = sum(nexts.values())
        markov_model[i] = {j: c / total for j, c in nexts.items()}
    return markov_model


# ======================================================
# STEP 4c: Item-based Collaborative Filtering
# ======================================================
def build_item_cf(train, n_items):
    user_item = pd.crosstab(train["CustomerID"], train["FoodID"])
    sim = cosine_similarity(user_item.T)
    np.fill_diagonal(sim, 0)
    return pd.DataFrame(sim, index=range(n_items), columns=range(n_items))


# ======================================================
# STEP 5: Recommendation functions
# ======================================================
def recommend_pop(pop_model, k=5):
    return pop_model[:k]

def recommend_markov(markov_model, last_item, k=5):
    if last_item in markov_model:
        return sorted(markov_model[last_item].items(),
                      key=lambda x: x[1], reverse=True)[:k]
    return []

def recommend_cf(cf_model, last_item, k=5):
    if last_item in cf_model.index:
        return cf_model.loc[last_item].sort_values(ascending=False).head(k).index.tolist()
    return []


# ======================================================
# STEP 6: Evaluation (Hit@K and MRR)
# ======================================================
def evaluate(test, train, pop_model, markov_model, cf_model, id2food, k_list=[1,5,10]):
    pairs = []
    for user, hist in test.groupby("CustomerID"):
        items = hist["FoodID"].tolist()
        train_items = train[train["CustomerID"] == user]["FoodID"].tolist()
        if len(train_items) > 0:
            last_item = train_items[-1]
            for item in items:
                pairs.append((user, last_item, item))
                last_item = item

   # print(f"\nTotal evaluation pairs in test set: {len(pairs)}\n")
    results = []
    for k in k_list:
        hit_pop = hit_markov = hit_cf = hit_ens = 0
        mrr_pop = mrr_markov = mrr_cf = mrr_ens = 0

        for _, last, true in pairs:
            # Popularity
            rec_pop = recommend_pop(pop_model, k)
            if true in rec_pop:
                hit_pop += 1
                mrr_pop += 1 / (rec_pop.index(true) + 1)

            # Markov
            rec_markov = [i for i, _ in recommend_markov(markov_model, last, k)]
            if true in rec_markov:
                hit_markov += 1
                mrr_markov += 1 / (rec_markov.index(true) + 1)

            # CF
            rec_cf = recommend_cf(cf_model, last, k)
            if true in rec_cf:
                hit_cf += 1
                mrr_cf += 1 / (rec_cf.index(true) + 1)

            # Ensemble (mix Markov + CF)
            rec_ens = list(dict.fromkeys(rec_markov + rec_cf))[:k]
            if true in rec_ens:
                hit_ens += 1
                mrr_ens += 1 / (rec_ens.index(true) + 1)

        n = len(pairs)
        results.append([f"pop_k{k}", hit_pop/n, mrr_pop/n])
        results.append([f"markov_k{k}", hit_markov/n, mrr_markov/n])
        results.append([f"cf_k{k}", hit_cf/n, mrr_cf/n])
        results.append([f"ens_k{k}", hit_ens/n, mrr_ens/n])

    return pd.DataFrame(results, columns=["Method", "Hit@K", "MRR"])

# ======================================================
# STEP 7: Predict next order for a given customer
# ======================================================
def predict_next_order(user_id, train, pop_model, markov_model, cf_model, id2food, k=5):
    user_hist = train[train["CustomerID"] == user_id]["FoodID"].tolist()
    if not user_hist:
        return [id2food[i] for i in recommend_pop(pop_model, k)]
    
    last_item = user_hist[-1]

    # Try Markov first
    rec_markov = [id2food[i] for i, _ in recommend_markov(markov_model, last_item, k)]
    
    if rec_markov:  # if we found valid Markov predictions
        return rec_markov[:k]
    else:  # fallback: CF or Popularity
        rec_cf = [id2food[i] for i in recommend_cf(cf_model, last_item, k)]
        if rec_cf:
            return rec_cf[:k]
        return [id2food[i] for i in recommend_pop(pop_model, k)]


# ======================================================
# MAIN EXECUTION
# ======================================================
if __name__ == "__main__":
    # Load (change path if you have real Excel file)
    df = load_dataset("order_details.xlsx")

    # Preprocess
    df, food2id, id2food = preprocess(df)

    # Train/Test Split
    train, test, cutoff = train_test_split(df)
    #print(f"Train: {len(train)}, Test: {len(test)}, Cutoff date: {cutoff}")

    # Models
    pop_model = build_popularity(train)
    markov_model = build_markov(train)
    cf_model = build_item_cf(train, len(food2id))

    # Evaluate
    # results = evaluate(test, train, pop_model, markov_model, cf_model, id2food)
    # print("\nEvaluation Results:\n", results)
    # Example: Predict next order for a specific customer
    customer_id = "U12"   # 🔹 change this to any customer ID you want
    predicted = predict_next_order(customer_id, train, pop_model, markov_model, cf_model, id2food, k=1)
    print(f"\nPredicted next orders for {customer_id}: {predicted}")

    # Sample prediction
    # sample_user = test["CustomerID"].iloc[0]
    # sample_hist = train[train["CustomerID"] == sample_user]["FoodID"].tolist()
    # if sample_hist:
    #     last_item = sample_hist[-1]
    #     print(f"\nSample user {sample_user}, last item: {id2food[last_item]}")
    #     print("Top-5 Popularity:", [id2food[i] for i in recommend_pop(pop_model, 5)])
    #     print("Top-5 Markov:", [id2food[i] for i, _ in recommend_markov(markov_model, last_item, 5)])
    #     print("Top-5 CF:", [id2food[i] for i in recommend_cf(cf_model, last_item, 5)])
