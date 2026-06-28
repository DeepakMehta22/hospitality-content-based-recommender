"""
01_data_cleaning_taxonomy.py
-----------------------------
Cleans and taxonomises raw hotel POS transaction data.

Input : transactions.xlsx  (sheet: 'Transaction Data')
Output: transactions_cleaned.csv  — cleaned and classified transaction records

Steps:
  1. Standardise item names to uppercase
  2. Fix typos and normalise spelling variants
  3. Consolidate item name variants into canonical forms
  4. Assign Record Type (Food / Beverage), Beverage Type, Food_classification,
     and Non Alcohol Classification to each row
"""

import re
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

def load_data(filepath: str, sheet_name: str = "Transaction Data") -> pd.DataFrame:
    df = pd.read_excel(filepath, sheet_name=sheet_name)
    return df.copy()


# ---------------------------------------------------------------------------
# 2. Basic text normalisation
# ---------------------------------------------------------------------------

def normalise_whitespace(name: str) -> str:
    """Collapse multiple spaces into one."""
    return re.sub(r" +", " ", name)


def clean_item_names(df: pd.DataFrame, col: str = "Items") -> pd.DataFrame:
    """Uppercase, strip, fix punctuation, and correct common typos."""

    df[col] = df[col].str.upper()

    # --- Typo / abbreviation corrections ---
    typo_map = {
        "BATERD":            "BATTERED",
        "PKG":               "PACKAGE",
        "PAKG":              "PACKAGE",
        "CHINKEN":           "CHICKEN",
        "RECOMDATION":       "RECOMMENDATION",
        "PARANTHA":          "PARATHA",
        "SHIRTT-SHIRT":      "SHIRT",
        "AERATED DRINK":     "AERATED BEVERAGES",
        "AERATED BEVERAGE":  "AERATED BEVERAGES",
        "BEVERAGESSS":       "BEVERAGES",
        "BEVERAGESS":        "BEVERAGES",
        "COFFEE CAPPUCCINO": "CAPPUCCINO",
        "CAPPUCCINO COFFEE": "CAPPUCCINO",
        "DAL MAKHNI":        "DAL MAKHANI",
        "CAPPUCINO":         "CAPPUCCINO",
        "BQT":               "BANQUET",
    }
    for wrong, right in typo_map.items():
        df[col] = df[col].str.replace(wrong, right, regex=False)

    # --- Punctuation / spacing ---
    df[col] = df[col].str.strip()
    df[col] = df[col].str.replace(" - ", " ", regex=False)
    df[col] = df[col].str.replace("-", " ", regex=False)
    df[col] = df[col].str.replace("[", " ", regex=False)
    df[col] = df[col].str.replace("]", " ", regex=False)
    df[col] = df[col].apply(normalise_whitespace)

    # --- Phrase simplifications ---
    df[col] = df[col].str.replace("CHOICE OF COFFEE", "COFFEE", regex=False)
    df[col] = df[col].str.replace("CHOICE OF TEA",    "TEA",    regex=False)
    df[col] = df[col].str.replace("CHOICE OF",        "",       regex=False)

    df[col] = df[col].str.strip()
    return df


# ---------------------------------------------------------------------------
# 3. Canonical name consolidation (contains-based rules)
# ---------------------------------------------------------------------------

def consolidate_items(df: pd.DataFrame, col: str = "Items") -> pd.DataFrame:
    """
    Map rows whose item name contains a key phrase to a canonical name.
    Rules are applied in order; later rules can override earlier ones.
    """

    rules = [
        ("EGGS",                "EGGS"),
        ("OMMELETTE",           "EGGS"),
        ("BISLERI",             "MINERAL WATER"),
        ("HIMALAYAN",           "MINERAL WATER"),
        ("HIMALYAN",            "MINERAL WATER"),
        ("7 UP",                "7 UP"),
        ("7UP",                 "7 UP"),
        ("DIET COKE",           "DIET COKE"),
        ("FRUIT JUICE",         "FRUIT JUICE"),
        ("HI TEABUFFET",        "BUFFET HIGH TEA"),
        ("OPEN FOOD",           "FOOD OPEN"),
        ("AERATED BEVERAGES",   "AERATED BEVERAGES"),
        ("FRESH LIME SODA",     "FRESH LIME SODA"),
        ("FRENCH FRIES",        "FRENCH FRIES"),
        ("MARGHERITA",          "MARGHERITA PIZZA"),
        ("HOT GULAB JAMUN",     "GULAB JAMUN"),
        ("GINGER ALE",          "GINGER ALE"),
        ("PEPSI",               "PEPSI"),
        ("TIRAMISU",            "TIRAMISU"),
        ("COLD COFFEE",         "COLD COFFEE"),
        ("MASALA TEA",          "MASALA TEA"),
        ("OMELETTE",            "OMELETTE"),
        ("IMPORTED BEER",       "IMPORTED BEER"),
        ("NAAN PLAIN",          "PLAIN NAAN"),
        ("SNACKS",              "SNACKS"),
        ("STEAMED BASMATI RICE","STEAMED BASMATI RICE"),
        # Buffet variants
        ("BUFFET BREAK FAST",   "BUFFET BREAKFAST"),
        ("BFAST",               "BUFFET BREAKFAST"),
        ("BREAK FAST BUFFET",   "BUFFET BREAKFAST"),
        ("HIGH TEA BUFFET",     "BUFFET HIGH TEA"),
        ("HI TEA",              "BUFFET HIGH TEA"),
        ("DINNER",              "BUFFET DINNER"),
        ("LUNCH",               "BUFFET LUNCH"),
        # Venue
        ("HALL HIRE",           "HALL HIRE"),
        ("HALL RENTAL",         "HALL HIRE"),
        ("SPACE RENTAL",        "HALL HIRE"),
        ("MEETING",             "MEETING PACKAGE"),
        # Indian food
        ("DAL MAKHANI",         "DAL MAKHANI"),
        ("DAL TADKA",           "DAL TADKA"),
        ("INDIAN BREADS",       "INDIAN BREADS"),
        ("TANDOORI ROTI",       "TANDOORI ROTI"),
        ("CHEF SPECIAL",        "CHEF RECOMMENDATION"),
        # Laundry
        ("DRY CLEANING",        "DRY CLEANING"),
        ("SHIRT",               "SHIRT LAUNDRY"),
        ("PANT",                "PANT LAUNDRY"),
        ("TROUSER",             "TROUSER LAUNDRY"),
        ("SAREE",               "SAREE LAUNDRY"),
        ("GOWN",                "GOWN LAUNDRY"),
        ("DRESS",               "DRESS LAUNDRY"),
        ("JACKET",              "JACKET LAUNDRY"),
        ("SOCKS",               "SOCKS LAUNDRY"),
        ("NAPKIN",              "NAPKIN LAUNDRY"),
        ("BED SHEET",           "BED SHEET LAUNDRY"),
        # Spa
        ("DEEP TISSUE MASSAGE", "DEEP TISSUE MASSAGE"),
        ("HEAD MASSAGE",        "HEAD MASSAGE"),
        ("CHAMPI",              "HEAD MASSAGE"),
        ("SWEDISH MASSAGE",     "SWEDISH MASSAGE"),
        ("AROMATHERAPY",        "AROMATHERAPY"),
        ("THERAPY",             "AROMATHERAPY"),
    ]

    for pattern, canonical in rules:
        mask = df[col].str.contains(pattern, na=False)
        df.loc[mask, col] = canonical

    # Beer variants — handled separately to preserve sub-brands
    df.loc[
        df[col].str.contains("KINGFISHER", na=False) &
        df[col].str.contains("PREMIUM", na=False), col
    ] = "KINGFISHER PREMIUM BEER"
    df.loc[
        df[col].str.contains("KINGFISHER", na=False) &
        df[col].str.contains("ULTRA", na=False), col
    ] = "KINGFISHER ULTRA BEER"
    df.loc[
        df[col].str.contains("KINGFISHER", na=False) &
        ~df[col].str.contains("PREMIUM", na=False) &
        ~df[col].str.contains("ULTRA", na=False), col
    ] = "KINGFISHER BEER"

    # Water variants
    df.loc[
        df[col].str.contains("WATER", na=False) &
        ~df[col].str.contains("COCONUT|TONIC|AERATED|SODA|LIME|SPARKLING|JUICE",
                               na=False, regex=True), col
    ] = "MINERAL WATER"
    df.loc[df[col].str.contains("COCONUT", na=False) & df[col].str.contains("WATER", na=False), col] = "COCONUT WATER"
    df.loc[df[col].str.contains("LIME",    na=False) & df[col].str.contains("WATER", na=False), col] = "FRESH LIME WATER"
    df.loc[df[col].str.contains("SPARKLING", na=False) & df[col].str.contains("WATER", na=False), col] = "SPARKLING WATER"
    df.loc[df[col].str.contains("TONIC",  na=False) & df[col].str.contains("WATER", na=False), col] = "TONIC WATER"

    df[col] = df[col].str.strip()
    return df


# ---------------------------------------------------------------------------
# 4. Classification helpers
# ---------------------------------------------------------------------------

def classify_as_alcohol(df, col, keyword):
    mask = df[col].str.find(keyword) != -1
    df.loc[mask, "Record Type"]   = "Beverage"
    df.loc[mask, "Beverage Type"] = "Alcoholic"


def classify_as_non_alcohol(df, col, keyword):
    mask = df[col].str.find(keyword) != -1
    df.loc[mask, "Record Type"]   = "Beverage"
    df.loc[mask, "Beverage Type"] = "Non-Alcoholic"


def assign_classifications(df: pd.DataFrame, col: str = "Items") -> pd.DataFrame:
    """Assign Record Type, Beverage Type, Non Alcohol Classification, Food_classification."""

    # Alcoholic beverages
    for kw in ["VODKA", "WHISKY", "WHISKEY", "BEER", "SCOTCH", "GIN",
                "KINGFISHER", "ALCOHOLIC", "PINT"]:
        classify_as_alcohol(df, col, kw)

    # Non-alcoholic beverages
    non_alc_map = {
        "NON ALCOHOLIC":    None,
        "COFFEE":           "Coffee",
        "CAPPUCCINO":       "Coffee",
        "COLD COFFEE":      "Coffee",
        "FILTER COFFEE":    "Coffee",
        "MASALA TEA":       "Tea",
        "ICED TEA":         "Tea",
        "TEA":              "Tea",
        "FRUIT JUICE":      "Juice",
        "JUICE":            "Juice",
        "MINERAL WATER":    "Water",
        "WATER":            "Water",
        "COCONUT WATER":    "Water",
        "SPARKLING WATER":  "Water",
        "SODA":             "Aerated",
        "FRESH LIME SODA":  "Aerated",
        "AERATED BEVERAGES":"Aerated",
        "COKE":             "Aerated",
        "PEPSI":            "Aerated",
        "7 UP":             "Aerated",
        "TONIC WATER":      "Aerated",
        "VIRGIN MOJITO":    "Aerated",
        "LASSI":            "Dairy",
        "HOT CHOCOLATE":    "Dairy",
        "TURMERIC":         "Dairy",
    }
    for kw, sub_class in non_alc_map.items():
        classify_as_non_alcohol(df, col, kw)
        if sub_class:
            df.loc[df[col].str.find(kw) != -1, "Non Alcohol Classification"] = sub_class

    # Food Record Type
    food_keywords = [
        "BATTER", "BIRYANI", "STEAK", "FRIES", "SNACKS", "BUFFET", "BANQUET",
        "VEGETABLE", "EGG", "CHICKEN", "FISH", "MUTTON", "PORK", "TENDERLOIN",
        "PRAWN", "CRAB", "CALAMARI", "LOBSTER", "NON VEG", "MURG",
        "PLATTER", "THALI", "BURGER", "PIZZA", "SANDWICH", "PASTA", "PIE",
        "DINNER", "LUNCH", "BREAKFAST", "BRUNCH", "PANEER", "PALAK", "CAKE",
        "PANCAKE", "CORN", "KICHDI", "COOKIE", "CROISSANT", "TIRAMISU",
        "RASMALAI", "HALWA", "CHEESE", "MUFFIN", "CHOLE", "ICE CREAM",
        "DARK CHOCOLATE", "TDH",
    ]
    for kw in food_keywords:
        df.loc[df[col].str.find(kw) != -1, "Record Type"] = "Food"

    # Food sub-classifications
    df.loc[df[col].str.contains("VEGETABLE", na=False), "Food_classification"] = "Veg"
    df.loc[df[col].str.contains(
        "EGG|CHICKEN|FISH|MUTTON|PORK|SEAFOOD|PRAWN|CRAB|CALAMARI|LOBSTER|NON VEG|MURG",
        na=False, regex=True), "Food_classification"] = "Non-Veg"
    df.loc[df[col].str.contains(
        "CAKE|COOKIE|CROISSANT|TIRAMISU|RASMALAI|HALWA|ICE CREAM|DARK CHOCOLATE|MUFFIN",
        na=False, regex=True), "Food_classification"] = "Dessert"
    df.loc[df[col].str.contains(
        "BUFFET|BANQUET|MEAL|THALI|TDH", na=False, regex=True), "Food_classification"] = "Buffet"
    df.loc[df[col].str.contains("SNACKS", na=False), "Food_classification"] = "Snack"
    df.loc[df[col].str.contains("CHOLE|PANEER|PALAK", na=False, regex=True), "Food_classification"] = "Veg"

    return df


# ---------------------------------------------------------------------------
# 5. Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(input_path: str, output_path: str = "transactions_cleaned.csv"):
    print("Loading data...")
    df = load_data(input_path)

    print("Cleaning item names...")
    df = clean_item_names(df)

    print("Consolidating item variants...")
    df = consolidate_items(df)

    print("Assigning classifications...")
    df = assign_classifications(df)

    print(f"Exporting to {output_path}...")
    df.to_csv(output_path, index=False)
    print(f"Done. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    # Update the path to point to your transaction data file
    run_pipeline("transactions.xlsx")
