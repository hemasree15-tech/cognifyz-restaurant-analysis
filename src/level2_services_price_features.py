"""Level 2: Table booking & online delivery, price range analysis, feature engineering."""
from common import *
df = load_clean(); out = []
def log(s=""): print(s); out.append(str(s))

log("== Task 1: Table Booking and Online Delivery ==")
tb, od = df["Has Table booking"].mean()*100, df["Has Online delivery"].mean()*100
log(f"Table booking: {tb:.1f}%  |  Online delivery: {od:.1f}%")
r = df.groupby("Has Table booking")["Aggregate rating"].mean(); log("Avg rating by table booking:\n" + r.round(3).to_string())
dl = (df.groupby("Price range")["Has Online delivery"].mean()*100).round(1)
log("% with online delivery by price range:\n" + dl.to_string())
fig, ax = plt.subplots(1, 2, figsize=(11,4))
r.rename({True:"With",False:"Without"}).plot.bar(ax=ax[0], title="Avg rating: table booking"); ax[0].set_ylim(0,4)
dl.plot.bar(ax=ax[1], title="% online delivery by price range"); savefig("l2_booking_delivery.png")

log("\n== Task 2: Price Range Analysis ==")
mc = df["Price range"].value_counts(); log(f"Most common price range: {mc.idxmax()} ({mc.max()} restaurants)\n" + mc.sort_index().to_string())
pr = df.groupby("Price range").agg(avg_rating=("Aggregate rating","mean"),
        color=("Rating color", lambda s: s.mode()[0])).round(3)
log("Avg rating and most common rating colour by price range:\n" + pr.to_string())
best = pr["avg_rating"].idxmax(); log(f"Highest average rating: price range {best} -> colour '{pr.loc[best,'color']}'")
pr.to_csv(TAB / "l2_price_range.csv")
cmap = {"Dark Green":"#1a7a1a","Green":"#4caf50","Yellow":"#e6c200","Orange":"#ff8c00","Red":"#d32f2f","White":"#cccccc"}
plt.figure(figsize=(6,4)); plt.bar(pr.index.astype(str), pr.avg_rating, color=[cmap.get(c,"grey") for c in pr.color])
plt.title("Avg rating by price range (bar = typical rating colour)"); plt.xlabel("Price range"); savefig("l2_price_range.png")

log("\n== Task 3: Feature Engineering ==")
df["Name Length"] = df["Restaurant Name"].str.len(); df["Address Length"] = df["Address"].str.len()
df["Has Table Booking"] = df["Has Table booking"].astype(int); df["Has Online Delivery"] = df["Has Online delivery"].astype(int)
df["Num Cuisines"] = df["Cuisines"].str.split(",").str.len().where(df["Cuisines"]!="Unknown", 0)
new = ["Name Length","Address Length","Has Table Booking","Has Online Delivery","Num Cuisines"]
log(df[new].describe().round(2).to_string())
log("Correlation with rating:\n" + df[new+["Aggregate rating"]].corr()["Aggregate rating"].drop("Aggregate rating").round(3).to_string())
df.to_csv(ROOT / "data" / "restaurants_features.csv", index=False)
(TAB / "l2_summary.txt").write_text("\n".join(out))
