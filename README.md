# Cognifyz Data Science Internship – Restaurant Analysis

Analysis of a ~9.5k-restaurant dataset (Zomato-style) covering all three internship levels. One script per level, as the brief requested.

| Level | Script | Tasks |
|---|---|---|
| 1 | `src/level1_exploration_and_geospatial.py` | Data exploration & preprocessing, descriptive analysis, geospatial analysis |
| 2 | `src/level2_services_price_features.py` | Table booking / online delivery, price range analysis, feature engineering |
| 3 | `src/level3_modeling_preferences_viz.py` | Rating prediction (LR / Decision Tree / Random Forest), cuisine preferences, visualizations |

## Run
```bash
pip install -r requirements.txt
./run_all.sh          # or: cd src && python level1_exploration_and_geospatial.py
```
Charts go to `outputs/figures/`, tables and text summaries to `outputs/tables/`.

## Key findings
- **Data:** 9,551 rows × 21 columns. Only `Cuisines` has missing values (9, filled with "Unknown"). Yes/No columns converted to booleans.
- **Target:** `Aggregate rating` is concentrated around 2.5–4; about 2,148 restaurants have rating 0 (unrated), a clear class imbalance versus the other classes.
- **Geography:** the dataset is dominated by country code 1 (India, ~91%), mainly New Delhi, Gurgaon and Noida. Coordinates correlate only weakly with rating; city/country matters more.
- **Top cuisines:** North Indian, Chinese, Fast Food.
- **Services:** 12.1% offer table booking, 25.7% online delivery. Restaurants with table booking average 3.44 vs 2.56 without. Online delivery is most common in price range 2 (41%).
- **Price:** range 1 is most common; average rating rises with price (2.00 → 3.82). Highest average is range 4 (typical colour: Yellow).
- **Modeling (80/20 split):** Linear Regression R² 0.33, Decision Tree 0.95, Random Forest 0.96 (RMSE 0.29).
  Caveat: `Votes` drives most of the Random Forest's importance (unrated restaurants have 0 votes), so the high R² partly reflects that. Dropping `Votes` would give a harder, more honest prediction problem.
- **Cuisines:** by votes, North Indian, Chinese, Italian lead; by average rating (≥30 restaurants), Sandwich, Steak, Sushi lead.

## Layout
```
data/      restaurants.csv (input), restaurants_features.csv (generated, Level 2)
src/       common.py + one script per level
outputs/   figures/ and tables/
```
