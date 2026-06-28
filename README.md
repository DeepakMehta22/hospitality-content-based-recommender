# Hotel Content-Based Recommendation System

A content-based filtering system built for a hotel chain to recommend F&B, spa, laundry, and other services to guests based on their past transaction history.

---

## Project Overview

This project analyses historical transaction data from multiple hotel properties to identify and recommend relevant items to returning customers. It uses **content-based filtering** — items are recommended based on their textual similarity to the last item a customer purchased, with classification metadata used to enrich the item representation.

### Key Features
- Cleans and standardises ~244,000 raw hotel POS transaction records
- Taxonomises items across food, beverage (alcoholic/non-alcoholic), spa, laundry, and banquet categories
- Builds a cosine-similarity model over item "soups" (name + classification tags)
- Generates top-N item recommendations per customer and per item
- Outputs two recommendation matrices: customer-level and item-level

---

## Pipeline

```
Raw Transaction Data (Excel)
        │
        ▼
01_data_cleaning_taxonomy.py
  - Standardise item names (typos, abbreviations, variants)
  - Classify items: Food / Beverage (Alcoholic / Non-Alcoholic) / Non-F&B
  - Tag food sub-types: Veg, Non-Veg, Dessert, Buffet, Snack
  - Export cleaned CSV
        │
        ▼
02a_content_recommender.py  (customer-level recommendations)
  - Load enriched transaction data
  - Further clean item names and remove noise
  - Build item "soup": Items + Classification + Non Alcohol Classification
  - Separate Food vs Non-Food item sets
  - Fit CountVectorizer + cosine similarity matrix for each set
  - For each customer → get last item → find top-N similar items
  - Export: customer_recommendations.csv
        │
        ▼
02b_revenue_recommender.py  (revenue-weighted recommendations)
  - Same pipeline as 02a but adds Cluster ID from customer segmentation
  - Recommendations are revenue-weighted using Amount|sum
  - Export: item_recommendations_revenue_weighted.csv
```

---

## Repository Structure

```
hotel-content-filtering/
│
├── README.md
│
├── src/
│   ├── 01_data_cleaning_taxonomy.py   # Item name cleaning & classification
│   ├── 02a_content_recommender.py     # Customer-level content recommender
│   └── 02b_revenue_recommender.py     # Revenue-weighted item recommender
│
├── data/
│   ├── sample_transactions.csv        # Sample input data (50 rows, anonymised)
│   └── sample_recommendations.csv     # Sample output recommendations
│
└── requirements.txt
```

---

## Input Data Schema

The raw transaction file should contain the following key columns:

| Column | Description |
|---|---|
| `Bill Number` | Unique bill/transaction identifier |
| `Customer ID` | Loyalty programme customer ID |
| `Customer Rank` | Customer tier rank |
| `Business Date` | Date of transaction |
| `Hotel Code` | Property code |
| `Hotel Name` | Property name (anonymised in sample) |
| `Hotel City` | City of property (anonymised in sample) |
| `Hotel Rank` | Property tier rank |
| `Outlet Name` | POS outlet name |
| `Outlet Name Level 1` | Outlet category (F&B, Banquet, Spa, Laundry, etc.) |
| `Items` | Raw item name as entered in POS |
| `JP Fuzzy Items` | Fuzzy-matched / normalised item name |
| `Category` | `Food Category` or `Non Food Category` |
| `Classification` | Item sub-classification (Veg, Non-Veg, Dessert, Alcoholic, etc.) |
| `Non Alcohol Classification` | Non-alcoholic beverage type (Tea, Coffee, Juice, Water, Aerated, Dairy) |
| `Quantity` | Number of units sold |
| `Amount` | Transaction amount |
| `Per Unit Price` | Per unit price |
| `Recency` | Days since last transaction |
| `Amount\|sum` | Total spend by customer (aggregated) |

---

## How It Works

### Step 1 — Data Cleaning (`01_data_cleaning_taxonomy.py`)
- Converts all item names to uppercase
- Corrects common typos (e.g. `BATERD` → `BATTERED`, `CHINKEN` → `CHICKEN`)
- Normalises variant spellings (e.g. `CAPPUCINO` → `CAPPUCCINO`, `PARANTHA` → `PARATHA`)
- Consolidates brand variants into canonical names (e.g. all Kingfisher variants → `KINGFISHER BEER`)
- Assigns `Record Type` (Food / Beverage), `Beverage Type` (Alcoholic / Non-Alcoholic), `Food_classification`, and `Non Alcohol Classification`

### Step 2 — Content Recommender (`02a_content_recommender.py`)
- Builds an **item soup**: concatenates `Items + Classification + Non Alcohol Classification`
- De-duplicates items to get a unique item catalogue (~22,000 items)
- Splits into **Food** and **Non-Food** sub-catalogues
- Fits a `CountVectorizer` on each and computes a **cosine similarity matrix**
- `get_recommendations(title, n)` — returns top-N similar items for any item name
- `get_recommendations_from_id(customer_id, n)` — fetches the customer's last item and returns recommendations
- Generates two output files:
  - **Customer-level**: columns = Customer IDs, rows = recommended items (top 10)
  - **Item-level**: columns = item names, rows = similar items (top 10)

### Step 3 — Revenue-Weighted Recommender (`02b_revenue_recommender.py`)
- Identical pipeline to Step 2 but incorporates `Cluster ID` from customer segmentation
- Recommendations are re-ranked by blending cosine similarity with normalised revenue contribution (`Amount|sum`)
- Useful for prioritising high-value upsell items

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

```python
from src.a_content_recommender import build_similarity_matrices, get_recommendations, build_item_catalogue
import pandas as pd

# Load your cleaned transaction data
df = pd.read_csv("data/sample_transactions.csv")

# Build item catalogue and similarity matrices
item_df = build_item_catalogue(df)
food, non_food, food_sim, nf_sim = build_similarity_matrices(item_df)

# Get top 5 recommendations for an item
get_recommendations("TANDOORI BROCCOLI", item_df, food, non_food, food_sim, nf_sim, n=5)

# Get recommendations for a customer by ID
get_recommendations_from_id("CUST001", df, item_df, food, non_food, food_sim, nf_sim, n=10)
```

---

## Sample Output

### Customer-Level Recommendations

| | CUST001 | CUST002 | CUST003 |
|---|---|---|---|
| 0 | EDAMAME TRUFFLE | SICHUAN VEG LANTERN | CAKE |
| 1 | CHOCOLATE TRUFFLE | THALI VEG | DRY FRUIT CAKE |
| 2 | EDAMAME KAMAMESHI | BENTO VEG | BLACK FOREST CAKE |
| ... | ... | ... | ... |

### Item-Level Recommendations

For `TANDOORI BROCCOLI`:

| Rank | Recommended Item | Similarity Score |
|---|---|---|
| 1 | BROCCOLI JALFREZI | 0.50 |
| 2 | CREAM OF BROCCOLI | 0.50 |
| 3 | TANDOORI GOBI | 0.50 |
| 4 | TANDOORI NAAN | 0.50 |
| 5 | TANDOORI PLATTER | 0.50 |

---

## Notes

- Items with similarity score ≥ 0.75 are excluded from recommendations (too similar / likely duplicates)
- Generic noise items (`OTHERS`, `S OTHERS`, `PICK UP`) are removed before modelling
- Food and Non-Food items are modelled separately to avoid cross-category noise
- The system uses `CountVectorizer` (not TF-IDF) since item soups are short and term frequency is not meaningful

---

## Data Privacy

All customer IDs, bill numbers, hotel names, and city names in the sample files are fully anonymised. The model was built on proprietary transaction data covering hotel F&B, spa, and ancillary services (2019–2021) and is not included in this repository.
