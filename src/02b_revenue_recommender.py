"""
02b_revenue_recommender.py
---------------------------
Revenue-weighted content-based recommender.

Extends 02a_content_recommender.py by incorporating:
  - Customer Cluster ID (from upstream segmentation model)
  - Revenue weighting: recommendations are re-ranked by blending cosine
    similarity with each item's normalised revenue contribution (Amount|sum)

Input : transactions_enriched.xlsx (sheet: 'Sheet1')
        Must include 'Cluster ID' and 'Amount|sum' columns.

Output:
  - item_recommendations_revenue_weighted.csv
"""

import warnings
import pandas as pd
import numpy as np

from src.a_content_recommender import (
    load_data,
    drop_noise_items,
    further_clean,
    build_item_catalogue,
    build_similarity_matrices,
    _NOISE_ITEMS,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Revenue map
# ---------------------------------------------------------------------------

def build_revenue_map(df: pd.DataFrame, amount_col: str = "Amount|sum") -> dict:
    """
    Build a normalised (0–1) revenue score per item.
    Uses the maximum Amount|sum across all items for normalisation.
    """
    item_revenue = df.groupby("Items")[amount_col].max()
    max_rev = item_revenue.max()
    if max_rev == 0:
        return {}
    return (item_revenue / max_rev).to_dict()


# ---------------------------------------------------------------------------
# Revenue-weighted recommendation
# ---------------------------------------------------------------------------

def get_revenue_weighted_recommendations(
    title: str,
    item_df: pd.DataFrame,
    food: pd.DataFrame,
    non_food: pd.DataFrame,
    food_sim,
    nf_sim,
    revenue_map: dict,
    n: int = 5,
    sim_weight: float = 0.6,
    rev_weight: float = 0.4,
) -> pd.DataFrame:
    """
    Return top-N recommendations blending cosine similarity and item revenue.

    Parameters
    ----------
    revenue_map : dict   Maps item name -> normalised revenue score (0–1).
    sim_weight  : float  Weight applied to cosine similarity score (default 0.6).
    rev_weight  : float  Weight applied to normalised revenue score (default 0.4).
    """
    title = title.upper()
    try:
        category = item_df.loc[item_df["Items"] == title, "Category"].iloc[0]
    except IndexError:
        raise ValueError(f"Item '{title}' not found in catalogue.")

    if category == "Food Category":
        idx_series = pd.Series(food.index, index=food["Items"])
        sim_scores = list(enumerate(food_sim[idx_series[title]]))
        items_df   = food
    else:
        idx_series = pd.Series(non_food.index, index=non_food["Items"])
        sim_scores = list(enumerate(nf_sim[idx_series[title]]))
        items_df   = non_food

    # Filter near-duplicates and get a wider candidate pool before re-ranking
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[1] < 0.75]
    sim_scores = sim_scores[: n * 3]

    # Blend similarity with revenue
    blended = []
    for idx, sim in sim_scores:
        item_name = items_df["Items"].iloc[idx]
        rev_score = revenue_map.get(item_name, 0.0)
        combined  = sim_weight * sim + rev_weight * rev_score
        blended.append((idx, sim, rev_score, combined))

    blended.sort(key=lambda x: x[3], reverse=True)
    blended = blended[: n + 5]

    indices = [b[0] for b in blended]
    recoms  = items_df["Items"].iloc[indices].copy().to_frame()
    recoms["sim_score"] = [b[1] for b in blended]
    recoms["rev_score"] = [b[2] for b in blended]
    recoms["combined"]  = [b[3] for b in blended]
    recoms = recoms[~recoms["Items"].isin(_NOISE_ITEMS)].dropna().head(n).reset_index(drop=True)

    recoms.loc[-1] = [title, 1.0, revenue_map.get(title, 0.0), 1.0]
    recoms.index = recoms.index + 1
    recoms.sort_index(inplace=True)
    return recoms


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(input_path: str):
    print("Loading data...")
    df = load_data(input_path)

    print("Dropping noise items...")
    df = drop_noise_items(df)

    print("Cleaning items...")
    df = further_clean(df)

    print("Building revenue map...")
    revenue_map = build_revenue_map(df)

    print("Building item catalogue...")
    item_df = build_item_catalogue(df)

    print("Building similarity matrices...")
    food, non_food, food_sim, nf_sim = build_similarity_matrices(item_df)

    print("Generating revenue-weighted item recommendations...")
    item_output = {}
    for item in df["Items"].drop_duplicates():
        try:
            recs = get_revenue_weighted_recommendations(
                item, item_df, food, non_food, food_sim, nf_sim, revenue_map, n=10
            )
            item_output[item] = recs["Items"].tolist()
        except (ValueError, KeyError):
            pass

    out_df = pd.DataFrame.from_dict(item_output).iloc[1:, :]
    out_df.to_csv("item_recommendations_revenue_weighted.csv")
    print("  Saved: item_recommendations_revenue_weighted.csv")
    print("Done.")


if __name__ == "__main__":
    # Update the path to point to your enriched transaction file
    run_pipeline("transactions_enriched.xlsx")
