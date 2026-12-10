"""Level 1: Data exploration, descriptive analysis, geospatial analysis."""
from common import *

df_raw = load_raw()
out = []
def log(s=""): print(s); out.append(str(s))

# ---- Task 1: exploration & preprocessing
log("== Task 1: Data Exploration and Preprocessing ==")
log(f"Rows: {df_raw.shape[0]}, Columns: {df_raw.shape[1]}")
miss = df_raw.isna().sum(); log("Missing values per column:\n" + miss[miss > 0].to_string())
df = load_clean()
log(f"After handling: missing Cuisines filled with 'Unknown' -> {df.isna().sum().sum()} missing remain")
log("Data types after conversion (Yes/No -> bool):\n" + df.dtypes.to_string())
log("\nAggregate rating distribution:")
log(df["Aggregate rating"].describe().to_string())
log(f"Restaurants with rating 0 (unrated): {(df['Aggregate rating']==0).sum()}")
bins = df["Rating text"].value_counts(); log("Rating text classes:\n" + bins.to_string())
log(f"Imbalance: largest class is {bins.max()/len(df):.1%} of data ({bins.idxmax()})")
plt.figure(figsize=(8,4)); sns.histplot(df["Aggregate rating"], bins=30)
plt.title("Distribution of Aggregate rating"); savefig("l1_rating_distribution.png")
plt.figure(figsize=(7,4)); order = ["Excellent","Very Good","Good","Average","Poor","Not rated"]
sns.countplot(data=df, x="Rating text", order=[o for o in order if o in bins.index])
plt.title("Rating classes (class imbalance)"); savefig("l1_rating_classes.png")

# ---- Task 2: descriptive analysis
log("\n== Task 2: Descriptive Analysis ==")
num = df.select_dtypes("number").drop(columns=["Restaurant ID","Country Code"])
stats = num.describe().T; stats["median"] = num.median(); stats.to_csv(TAB / "l1_numeric_stats.csv")
log(stats.round(2).to_string())
top_c = df["Country Code"].value_counts(); top_city = df["City"].value_counts().head(10)
top_cu = explode_cuisines(df)["Cuisine"].value_counts().head(10)
log("\nTop country codes:\n" + top_c.head(10).to_string())
log("\nTop 10 cities:\n" + top_city.to_string()); log("\nTop 10 cuisines:\n" + top_cu.to_string())
top_cu.to_csv(TAB / "l1_top_cuisines.csv"); top_city.to_csv(TAB / "l1_top_cities.csv")
fig, ax = plt.subplots(1, 3, figsize=(17,4.5))
top_c.head(8).plot.bar(ax=ax[0], title="Restaurants by Country Code")
top_city.plot.bar(ax=ax[1], title="Top 10 cities"); top_cu.plot.bar(ax=ax[2], title="Top 10 cuisines")
savefig("l1_categorical_distributions.png")

# ---- Task 3: geospatial
log("\n== Task 3: Geospatial Analysis ==")
geo = df[(df.Longitude != 0) & (df.Latitude != 0)]
log(f"Rows with valid coordinates: {len(geo)} of {len(df)}")
plt.figure(figsize=(12,6))
sc = plt.scatter(geo.Longitude, geo.Latitude, c=geo["Aggregate rating"], s=6, cmap="RdYlGn", alpha=.7)
plt.colorbar(sc, label="Aggregate rating"); plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.title("Restaurant locations coloured by rating"); savefig("l1_map_all.png")
india = geo[geo["Country Code"] == geo["Country Code"].mode()[0]]
plt.figure(figsize=(8,8))
plt.scatter(india.Longitude, india.Latitude, c=india["Aggregate rating"], s=6, cmap="RdYlGn", alpha=.7)
plt.xlim(67,90); plt.ylim(6,36); plt.title("Most common country (zoomed)"); savefig("l1_map_zoom.png")
cr = df.groupby("City").agg(n=("City","size"), avg=("Aggregate rating","mean")).query("n>=20").sort_values("avg")
log("Avg rating by city (>=20 restaurants), lowest 5 / highest 5:\n" + pd.concat([cr.head(5), cr.tail(5)]).round(2).to_string())
rated = geo[geo["Aggregate rating"] > 0]
corr = rated[["Longitude","Latitude","Aggregate rating"]].corr()["Aggregate rating"]
log("Correlation of coordinates with rating (rated only):\n" + corr.round(3).to_string())
log("Conclusion: raw lat/long correlate only weakly with rating; location matters through city/country, not coordinates linearly.")
(TAB / "l1_summary.txt").write_text("\n".join(out))
