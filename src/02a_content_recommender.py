"""
02a_content_recommender.py
---------------------------
Content-based item recommender using cosine similarity.

Input : transactions_enriched.xlsx (sheet: 'Sheet1')
        An enriched transaction file with pre-computed RFM features,
        cluster IDs, and fuzzy-matched / normalised item names.
        The fuzzy-matched column should be named 'JP Fuzzy Items'.

Output:
  - customer_recommendations.csv  — Customer-level recommendations (columns = Customer IDs)
  - item_recommendations.csv      — Item-level recommendations (columns = item names)

Algorithm:
  1. Build an item "soup" = Items + Classification + Non Alcohol Classification
  2. Fit CountVectorizer separately for Food and Non-Food item catalogues
  3. Compute cosine similarity matrix for each catalogue
  4. For a given item, return top-N most similar items (similarity < 0.75 threshold
     excludes near-duplicates / exact variants)
  5. For a given customer, derive recommendation from their last purchased item
"""

import re
import warnings
import pandas as pd
import numpy as np
from collections import OrderedDict
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Load & prepare data
# ---------------------------------------------------------------------------

def load_data(filepath: str, sheet_name: str = "Sheet1") -> pd.DataFrame:
    """Load enriched transaction file. Renames fuzzy-matched column to 'Items'."""
    data = pd.read_excel(filepath, sheet_name=sheet_name, engine="pyxlsb")
    df = data.copy()
    df = df.rename(columns={"Items": "Original_Items", "JP Fuzzy Items": "Items"})
    return df


def drop_noise_items(df: pd.DataFrame) -> pd.DataFrame:
    """Remove generic placeholder items that add no signal."""
    noise = ["OTHERS", "S OTHERS", "PICK UP", "LIQOUR LICENSE"]
    return df.drop(df[df["Items"].isin(noise)].index)


# ---------------------------------------------------------------------------
# 2. Additional item cleaning (applied after fuzzy matching)
# ---------------------------------------------------------------------------

_CLEAN_RE = re.compile(r"[^A-Za-z0-9 ]+")
_NUM_RE   = re.compile(r"^\d+\s|\s\d+\s|\s\d+$")
_UNIT_RE  = re.compile(r"\d+(ML|GRAMS|KG|\s)")


def clean_item(name: str) -> str:
    """Remove special characters, stray numbers, and unit strings."""
    name = _CLEAN_RE.sub("", name)
    name = _NUM_RE.sub(" ", name)
    name = _UNIT_RE.sub(" ", name)
    return re.sub(r" +", " ", name).strip()


def further_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply targeted fixes and general string cleaning to the Items column."""

    # Targeted fixes
    df.loc[df["Items"].str.contains("CAKE", na=False) & df["Items"].str.contains("CHOCOLATE", na=False), "Items"] = "CHOCOLATE CAKE"
    df.loc[df["Items"].str.contains("CAKE", na=False) & df["Items"].str.contains("CREAM",     na=False), "Items"] = "CREAM CAKE"
    df.loc[df["Items"].str.contains("CHENIN BLANC", na=False), "Items"] = "CHENIN BLANC"
    df.loc[df["Items"].str.contains("CAR",  na=False) & df["Items"].str.contains("HIRE", na=False), "Items"] = "CAR HIRE"
    df.loc[df["Items"].str.contains("HALL ", na=False), "Items"] = "HALL HIRE"
    df.loc[df["Items"].str.contains("7 UP ", na=False), "Items"] = "7UP"

    # Remove weight/size qualifiers
    df["Items"] = df["Items"].str.replace("BANQUET", "", regex=False)
    for size in ["1 KG", "1KG", "1/2 KG", "01 KG"]:
        df["Items"] = df["Items"].str.replace(size, "", regex=False)
    df["Items"] = df["Items"].str.strip()

    # Normalise alcohol classification label
    df.loc[df["Non Alcohol Classification"].str.contains("Alcohol", na=False),
           "Non Alcohol Classification"] = "Alcoholic"

    # General cleaner
    df["Items"] = df["Items"].apply(clean_item)
    df = df[df["Items"].notna()]
    df["Items"] = df["Items"].str.strip()
    df = df[df["Items"].str.len() > 1]
    df["Items"] = df["Items"].replace(r"^\s*$", np.nan, regex=True)
    df.loc[df["Items"].str.contains("EXCLUDE", na=False), "Items"] = np.nan
    df = df[df["Items"].notna()]

    return df


# ---------------------------------------------------------------------------
# 3. Build item catalogue with "soup"
# ---------------------------------------------------------------------------

FEATURES = ["Items", "Classification", "Non Alcohol Classification"]


def _clean_field(x):
    if isinstance(x, list):
        return [str.upper(i.replace(" ", " ")) for i in x]
    return str.upper(x.replace(" ", " ")) if isinstance(x, str) else ""


def build_item_catalogue(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a de-duplicated item catalogue and build a 'soup' feature
    by concatenating item name + classification tags.
    Duplicate tokens within a soup are removed to avoid double-weighting.
    """
    df2 = pd.DataFrame()
    for feat in FEATURES:
        df2[feat] = df[feat].apply(_clean_field)
    df2["Category"] = df["Category"].values

    df2 = df2.drop_duplicates("Items").reset_index(drop=True)

    df2["soup"] = df2.apply(lambda row: " ".join(row[f] for f in FEATURES), axis=1)
    df2["soup"] = (
        df2["soup"]
        .str.split()
        .apply(lambda tokens: list(OrderedDict.fromkeys(tokens)))
        .str.join(" ")
    )
    return df2


# ---------------------------------------------------------------------------
# 4. Build similarity matrices
# ---------------------------------------------------------------------------

def build_similarity_matrices(item_df: pd.DataFrame):
    """
    Fit a CountVectorizer and compute cosine similarity matrices
    separately for Food and Non-Food items.
    Returns: food_df, non_food_df, food_sim, nf_sim
    """
    food     = item_df[item_df["Category"] == "Food Category"].reset_index(drop=True)
    non_food = item_df[item_df["Category"] != "Food Category"].reset_index(drop=True)

    cv1 = CountVectorizer(stop_words="english")
    food_sim = cosine_similarity(cv1.fit_transform(food["soup"]))

    cv2 = CountVectorizer(stop_words="english")
    nf_sim = cosine_similarity(cv2.fit_transform(non_food["soup"]))

    return food, non_food, food_sim, nf_sim


# ---------------------------------------------------------------------------
# 5. Recommendation functions
# ---------------------------------------------------------------------------

_NOISE_ITEMS = {"SINCE", "MESSAGE", "MESSAGES", "BUFFET"}


def get_recommendations(title: str, item_df, food, non_food, food_sim, nf_sim,
                         n: int = 5) -> pd.DataFrame:
    """
    Return top-N content-based recommendations for a given item name.

    Items with cosine similarity >= 0.75 are excluded (near-duplicates).
    The input item is prepended at rank 0 with a score of 1.0.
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

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[1] < 0.75]
    sim_scores = sim_scores[: n + 5]

    indices = [s[0] for s in sim_scores]
    recoms  = items_df["Items"].iloc[indices].copy().to_frame()
    recoms["scores"] = [s[1] for s in sim_scores]
    recoms = recoms[~recoms["Items"].isin(_NOISE_ITEMS)].dropna().head(n).reset_index(drop=True)

    # Prepend the query item itself at rank 0
    recoms.loc[-1] = [title, 1.0]
    recoms.index = recoms.index + 1
    recoms.sort_index(inplace=True)
    return recoms


def get_recommendations_from_id(customer_id, df, item_df, food, non_food,
                                  food_sim, nf_sim, n: int = 5) -> pd.DataFrame:
    """Return recommendations based on the customer's most recent item purchase."""
    last_item = df.loc[df["Customer ID"] == customer_id].iloc[-1]["Items"]
    return get_recommendations(last_item, item_df, food, non_food, food_sim, nf_sim, n)


# ---------------------------------------------------------------------------
# 6. Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(input_path: str):
    print("Loading data...")
    df = load_data(input_path)
    print(f"  Unique customers : {df['Customer ID'].nunique()}")
    print(f"  Unique bills     : {df['Bill Number'].nunique()}")

    print("Dropping noise items...")
    df = drop_noise_items(df)

    print("Cleaning items...")
    df = further_clean(df)

    print("Building item catalogue...")
    item_df = build_item_catalogue(df)

    print("Building similarity matrices...")
    food, non_food, food_sim, nf_sim = build_similarity_matrices(item_df)
    print(f"  Food items     : {len(food)}")
    print(f"  Non-food items : {len(non_food)}")

    # --- Customer-level recommendations ---
    print("Generating customer-level recommendations...")
    customer_output = {}
    for i, c_id in enumerate(df["Customer ID"].drop_duplicates(), 1):
        if i % 5000 == 0:
            print(f"  Processed {i} customers...")
        recs = get_recommendations_from_id(
            c_id, df, item_df, food, non_food, food_sim, nf_sim, n=10
        )
        customer_output[c_id]           = recs["Items"].tolist()
        customer_output[f"{c_id}_conf"] = [f"{s * 100:.2f}" for s in recs["scores"].tolist()]

    pd.DataFrame.from_dict(customer_output).to_csv("customer_recommendations.csv")
    print("  Saved: customer_recommendations.csv")

    # --- Item-level recommendations ---
    print("Generating item-level recommendations...")
    item_output = {}
    for item in df["Items"].drop_duplicates():
        try:
            recs = get_recommendations(
                item, item_df, food, non_food, food_sim, nf_sim, n=10
            )
            item_output[item] = recs["Items"].tolist()
        except (ValueError, KeyError):
            pass

    item_out_df = pd.DataFrame.from_dict(item_output).iloc[1:, :]
    item_out_df.to_csv("item_recommendations.csv")
    print("  Saved: item_recommendations.csv")

    print("Done.")


if __name__ == "__main__":
    # Update the path to point to your enriched transaction file
    run_pipeline("transactions_enriched.xlsx")
