"""Level 3: Predictive modelling, customer preference analysis, visualization."""
from common import *
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

df = load_clean(); out = []
def log(s=""): print(s); out.append(str(s))

log("== Task 1: Predictive Modeling ==")
d = df.copy()
d["Name Length"] = d["Restaurant Name"].str.len(); d["Address Length"] = d["Address"].str.len()
d["Num Cuisines"] = d["Cuisines"].str.split(",").str.len().where(d["Cuisines"]!="Unknown", 0)
for c in ["Has Table booking","Has Online delivery","Is delivering now","Switch to order menu"]: d[c] = d[c].astype(int)
d["City"] = d["City"].map(d["City"].value_counts()).rename("city_freq")  # frequency encoding
top = explode_cuisines(df)["Cuisine"].value_counts().head(15).index
for c in top: d["cuisine_"+c] = df["Cuisines"].str.contains(c, regex=False).astype(int)
# Votes is kept: it is a legitimate feature, but note it is strongly tied to rating.
feats = ["Country Code","City","Longitude","Latitude","Average Cost for two","Price range","Votes","Name Length",
         "Address Length","Num Cuisines","Has Table booking","Has Online delivery","Is delivering now"] + ["cuisine_"+c for c in top]
X, y = d[feats], d["Aggregate rating"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
models = {"Linear Regression": LinearRegression(), "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
          "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)}
rows = []
for n, m in models.items():
    m.fit(Xtr, ytr); p = m.predict(Xte)
    rows.append({"Model": n, "R2": r2_score(yte,p), "RMSE": mean_squared_error(yte,p)**.5, "MAE": mean_absolute_error(yte,p)})
res = pd.DataFrame(rows).round(3); log(res.to_string(index=False)); res.to_csv(TAB / "l3_model_results.csv", index=False)
imp = pd.Series(models["Random Forest"].feature_importances_, index=feats).sort_values(ascending=False)
log("Top Random Forest feature importances:\n" + imp.head(8).round(3).to_string())
plt.figure(figsize=(7,5)); imp.head(12)[::-1].plot.barh(title="Random Forest feature importance"); savefig("l3_feature_importance.png")
plt.figure(figsize=(5,5)); plt.scatter(yte, models["Random Forest"].predict(Xte), s=5, alpha=.4)
plt.plot([0,5],[0,5],"r--"); plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("Random Forest: actual vs predicted"); savefig("l3_actual_vs_pred.png")

log("\n== Task 2: Customer Preference Analysis ==")
ex = explode_cuisines(df)
g = ex.groupby("Cuisine").agg(restaurants=("Cuisine","size"), votes=("Votes","sum"), avg_rating=("Aggregate rating","mean"))
pop = g.sort_values("votes", ascending=False).head(10); log("Most popular cuisines by votes:\n" + pop.round(2).to_string())
best = g[g.restaurants >= 30].sort_values("avg_rating", ascending=False).head(10)
log("Highest rated cuisines (>=30 restaurants):\n" + best.round(2).to_string())
g.sort_values("votes", ascending=False).to_csv(TAB / "l3_cuisine_stats.csv")

log("\n== Task 3: Data Visualization ==")
fig, ax = plt.subplots(1, 2, figsize=(14,5))
pop.votes[::-1].plot.barh(ax=ax[0], title="Top cuisines by total votes")
best.avg_rating[::-1].plot.barh(ax=ax[1], title="Highest avg rating (>=30 restaurants)"); savefig("l3_cuisines.png")
cities = df.groupby("City").agg(n=("City","size"), avg=("Aggregate rating","mean")).query("n>=50").avg.sort_values(ascending=False).head(15)
plt.figure(figsize=(9,5)); cities[::-1].plot.barh(title="Avg rating by city (>=50 restaurants)"); savefig("l3_city_ratings.png")
fig, ax = plt.subplots(1, 3, figsize=(16,4.5))
sns.boxplot(data=df, x="Price range", y="Aggregate rating", ax=ax[0])
sns.scatterplot(data=df[df.Votes<5000], x="Votes", y="Aggregate rating", s=6, alpha=.4, ax=ax[1])
sns.boxplot(data=df, x="Has Online delivery", y="Aggregate rating", ax=ax[2]); savefig("l3_features_vs_rating.png")
plt.figure(figsize=(7,6)); sns.heatmap(d[["Aggregate rating","Votes","Price range","Average Cost for two","Name Length","Num Cuisines","Has Table booking","Has Online delivery"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap"); savefig("l3_correlation_heatmap.png")
(TAB / "l3_summary.txt").write_text("\n".join(out))
