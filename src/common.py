"""Shared helpers: paths, loading and light cleaning."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "restaurants.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

def load_raw():
    return pd.read_csv(DATA, encoding="utf-8-sig")

def load_clean():
    """Raw data with missing cuisines filled and yes/no columns converted to booleans."""
    df = load_raw()
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    for c in ["Has Table booking", "Has Online delivery", "Is delivering now", "Switch to order menu"]:
        df[c] = df[c].map({"Yes": True, "No": False})
    return df

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()

def explode_cuisines(df):
    d = df.assign(Cuisine=df["Cuisines"].str.split(",")).explode("Cuisine")
    d["Cuisine"] = d["Cuisine"].str.strip()
    return d[d["Cuisine"] != "Unknown"]
