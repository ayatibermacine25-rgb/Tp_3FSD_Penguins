"""PenguinLab - Palmer Penguins data exploration studio.

Pages: Overview, Species analysis, Measurements, Relationships, Prediction Lab,
Data quality, Data dictionary & cleaning log, Conclusions & limits.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------ config
st.set_page_config(page_title="PenguinLab | Palmer Penguins", page_icon="🐧",
                   layout="wide", initial_sidebar_state="expanded")

DATA_URL = ("https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
            "main/inst/extdata/penguins.csv")
LOCAL_CSV = Path(__file__).parent / "data" / "penguins.csv"

SPECIES = ["Adelie", "Chinstrap", "Gentoo"]
SPECIES_COLORS = {"Adelie": "#3D6A8C", "Chinstrap": "#D98C3F", "Gentoo": "#3BA99C"}
SEX_COLORS = {"Female": "#B5651D", "Male": "#3D6A8C", "Unknown": "#9AA7B2"}
MEASURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
LABELS = {
    "bill_length_mm": "Bill length (mm)", "bill_depth_mm": "Bill depth (mm)",
    "flipper_length_mm": "Flipper length (mm)", "body_mass_g": "Body mass (g)",
}
PLOT = dict(template="plotly_white", font=dict(family="Inter, sans-serif", size=13),
            margin=dict(t=50, b=30, l=10, r=10))

st.markdown("""
<style>
 .block-container {padding-top: 2rem; max-width: 1300px;}
 [data-testid="stMetric"] {background:#fff;border:1px solid #E3EAF0;padding:14px 18px;
    border-radius:14px;box-shadow:0 2px 8px rgba(30,60,90,.04);}
 [data-testid="stMetricLabel"] {color:#5B6E7C;}
 .hero {padding:26px 30px;border-radius:18px;margin-bottom:18px;
    background:linear-gradient(110deg,#DCE9F2 0%,#E1F3F0 100%);}
 .hero h1 {color:#173B4D;margin:0 0 4px 0;font-size:2.1rem;}
 .hero p {color:#4A6272;margin:0;}
 .insight {border-left:4px solid #3BA99C;background:#F2F8F7;padding:10px 14px;
    border-radius:0 10px 10px 0;margin:6px 0 18px 0;font-size:.93rem;color:#2B4350;}
 .insight b.no {color:#B5651D;}
 .charter {background:#fff;border:1px solid #E3EAF0;border-radius:14px;padding:14px 20px;}
 .badge {display:inline-block;background:#173B4D;color:#fff;border-radius:20px;
    padding:3px 12px;font-size:.8rem;margin-bottom:8px;}
</style>
""", unsafe_allow_html=True)


def insight(seen: str, not_seen: str):
    """Required TP3 caption under each chart: what we see / what we cannot conclude."""
    st.markdown(f"<div class='insight'><b>What we observe:</b> {seen}<br>"
                f"<b class='no'>What we cannot conclude:</b> {not_seen}</div>",
                unsafe_allow_html=True)


def chart(fig, height=380):
    fig.update_layout(height=height, **PLOT)
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading Palmer Penguins dataset...")
def load_raw() -> tuple[pd.DataFrame, str]:
    try:
        return pd.read_csv(DATA_URL), "GitHub (allisonhorst/palmerpenguins)"
    except Exception:
        if LOCAL_CSV.exists():
            return pd.read_csv(LOCAL_CSV), "local copy (data/penguins.csv)"
        raise


@st.cache_data
def prepare(raw: pd.DataFrame):
    """Original data is never modified: all steps work on copies."""
    dedup = raw.drop_duplicates().copy()
    analysis = dedup.dropna(subset=MEASURES + ["species"]).copy()
    analysis["sex"] = analysis["sex"].str.title().fillna("Unknown")   # keep rows, label gap
    analysis["body_mass_kg"] = analysis["body_mass_g"] / 1000          # derived variable
    analysis["bill_ratio"] = analysis["bill_length_mm"] / analysis["bill_depth_mm"]
    analysis["species"] = pd.Categorical(analysis["species"], SPECIES, ordered=True)
    return dedup, analysis


try:
    raw_df, source = load_raw()
except Exception as exc:
    st.error("Could not load the dataset (no internet and no local copy).")
    st.exception(exc)
    st.stop()

need = ["species", "island", *MEASURES, "sex", "year"]
if any(c not in raw_df.columns for c in need):
    st.error(f"Missing columns: {[c for c in need if c not in raw_df.columns]}")
    st.stop()

dedup_df, base = prepare(raw_df)

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🐧 PenguinLab")
st.sidebar.caption("Palmer Penguins · Data exploration studio")
PAGES = ["Overview", "Species analysis", "Measurements", "Relationships",
         "Prediction Lab", "Data quality", "Dictionary & cleaning log",
         "Conclusions & limits"]
page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Data filters**")

OPTIONS = {
    "f_species": [s for s in SPECIES if s in base["species"].astype(str).unique()],
    "f_island": sorted(base["island"].unique()),
    "f_sex": sorted(base["sex"].unique()),
    "f_year": sorted(base["year"].unique()),
}
for k, v in OPTIONS.items():
    st.session_state.setdefault(k, v)
if st.sidebar.button("↺ Reset filters", width="stretch"):
    for k, v in OPTIONS.items():
        st.session_state[k] = v
    st.rerun()

st.sidebar.multiselect("Species", OPTIONS["f_species"], key="f_species")
st.sidebar.multiselect("Island", OPTIONS["f_island"], key="f_island")
st.sidebar.multiselect("Recorded sex", OPTIONS["f_sex"], key="f_sex")
st.sidebar.multiselect("Observation year", OPTIONS["f_year"], key="f_year")

df = base[
    base["species"].astype(str).isin(st.session_state["f_species"])
    & base["island"].isin(st.session_state["f_island"])
    & base["sex"].isin(st.session_state["f_sex"])
    & base["year"].isin(st.session_state["f_year"])
].copy()
df["species"] = df["species"].astype(str)

st.sidebar.markdown(f"<span class='badge'>{len(df)} / {len(base)} observations</span>",
                    unsafe_allow_html=True)
st.sidebar.caption(f"Source: {source}")

if df.empty and page not in ("Data quality", "Dictionary & cleaning log",
                             "Conclusions & limits", "Prediction Lab"):
    st.warning("No observations match the current filters. Use **Reset filters** in the sidebar.")
    st.stop()


def hero(title, subtitle):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
                unsafe_allow_html=True)


# ================================================================== OVERVIEW
if page == "Overview":
    hero("Explore the penguins of Palmer Station",
         "Morphology, species patterns and measurement relationships — 3 species, 3 islands, 2007-2009.")

    c = st.columns(4)
    c[0].metric("Observations", f"{len(df):,}")
    c[1].metric("Species", df["species"].nunique())
    c[2].metric("Islands", df["island"].nunique())
    c[3].metric("Mean body mass", f"{df['body_mass_g'].mean():,.0f} g")
    c = st.columns(4)
    c[0].metric("Mean flipper length", f"{df['flipper_length_mm'].mean():.1f} mm")
    c[1].metric("Mean bill length", f"{df['bill_length_mm'].mean():.1f} mm")
    c[2].metric("Mean bill depth", f"{df['bill_depth_mm'].mean():.1f} mm")
    c[3].metric("Missing values (source)", int(raw_df.isna().sum().sum()))

    l, r = st.columns(2)
    with l:
        st.markdown("#### Species distribution")
        sc = df["species"].value_counts().reindex(SPECIES).dropna().reset_index()
        sc.columns = ["Species", "Observations"]
        fig = px.pie(sc, names="Species", values="Observations", hole=0.55,
                     color="Species", color_discrete_map=SPECIES_COLORS,
                     category_orders={"Species": SPECIES})
        fig.update_traces(sort=False, textinfo="percent+label",
                          hovertemplate="%{label}: %{value} penguins (%{percent})")
        fig.update_layout(showlegend=False)
        fig.add_annotation(text=f"<b>{len(df)}</b><br>penguins", showarrow=False,
                           font=dict(size=18))
        chart(fig)
        top = sc.sort_values("Observations").iloc[-1]
        insight(f"{top['Species']} is the most represented species "
                f"({top['Observations'] / sc['Observations'].sum():.0%} of the filtered sample).",
                "Sample shares are not population shares: the colony counts were not randomly sampled.")
    with r:
        st.markdown("#### Observations by island and species")
        ic = df.groupby(["island", "species"]).size().reset_index(name="Observations")
        fig = px.bar(ic, x="island", y="Observations", color="species",
                     color_discrete_map=SPECIES_COLORS, text="Observations",
                     category_orders={"species": SPECIES},
                     labels={"island": "Island", "species": "Species"})
        chart(fig)
        insight("Adelie is found on all three islands, while Gentoo is only on Biscoe and "
                "Chinstrap only on Dream (unfiltered data).",
                "Island and species are confounded here, so island effects cannot be separated from species effects.")

    st.markdown("#### Dataset preview")
    st.dataframe(df.drop(columns=["body_mass_kg"]).head(15),
                 width="stretch", hide_index=True)
    st.download_button("⬇ Download filtered data (CSV)", df.to_csv(index=False).encode(),
                       "penguins_filtered.csv", "text/csv")

# ================================================================== SPECIES
elif page == "Species analysis":
    hero("Species analysis", "How do the three species differ on each measurement?")
    m = st.selectbox("Measurement", MEASURES, format_func=LABELS.get, index=3)

    l, r = st.columns(2)
    with l:
        g = df.groupby("species")[m].agg(["mean", "std", "count"]).reset_index()
        fig = px.bar(g, x="species", y="mean", error_y="std", color="species",
                     color_discrete_map=SPECIES_COLORS, text_auto=".1f",
                     labels={"species": "Species", "mean": LABELS[m]},
                     title=f"Mean {LABELS[m]} (± 1 SD)")
        fig.update_layout(showlegend=False)
        chart(fig)
    with r:
        fig = px.box(df, x="species", y=m, color="species", points="outliers",
                     color_discrete_map=SPECIES_COLORS, category_orders={"species": SPECIES},
                     labels={"species": "Species", m: LABELS[m]},
                     title=f"Distribution of {LABELS[m]}")
        fig.update_layout(showlegend=False)
        chart(fig)

    means = g.set_index("species")["mean"]
    if len(means) >= 2:
        hi, lo = means.idxmax(), means.idxmin()
        insight(f"{hi} has the highest mean {LABELS[m].lower()} ({means[hi]:.1f}), "
                f"{means[hi] / means[lo] - 1:+.0%} versus {lo} ({means[lo]:.1f}).",
                "Means hide overlap: check the boxes — wide overlap means the measurement alone "
                "cannot reliably identify an individual's species.")

    st.markdown("#### Group comparison table")
    summ = df.groupby("species")[MEASURES].agg(["count", "mean", "median", "std"]).round(2)
    st.dataframe(summ, width="stretch")

    st.markdown("#### Which measurement separates species best?")
    rows = []
    for k in MEASURES:
        gm = df.groupby("species")[k]
        between = gm.mean().var(ddof=0)
        within = gm.var().mean()
        rows.append({"Measurement": LABELS[k],
                     "Separation ratio (between / within variance)": round(between / within, 2)})
    sep = pd.DataFrame(rows).sort_values("Separation ratio (between / within variance)",
                                         ascending=False)
    fig = px.bar(sep, x="Separation ratio (between / within variance)", y="Measurement",
                 orientation="h", text_auto=".2f")
    fig.update_traces(marker_color="#3D6A8C")
    chart(fig, 300)
    insight(f"{sep.iloc[0]['Measurement']} has the largest between-species vs within-species spread.",
            "This is a descriptive index, not a statistical test or a classifier.")

# ================================================================== MEASUREMENTS
elif page == "Measurements":
    hero("Measurements", "Distributions, bill morphology and sex differences.")
    l, r = st.columns(2)
    with l:
        fig = px.histogram(df, x="body_mass_g", color="species", nbins=25, marginal="box",
                           opacity=0.75, color_discrete_map=SPECIES_COLORS,
                           category_orders={"species": SPECIES},
                           labels={"body_mass_g": "Body mass (g)", "species": "Species"},
                           title="Body mass distribution")
        chart(fig, 430)
        insight("Gentoo forms a separate, heavier group; Adelie and Chinstrap overlap strongly.",
                "Overlap in mass does not mean the species are similar in other measurements.")
    with r:
        fig = px.scatter(df, x="bill_length_mm", y="bill_depth_mm", color="species",
                         color_discrete_map=SPECIES_COLORS, opacity=0.8,
                         category_orders={"species": SPECIES},
                         hover_data=["island", "sex", "body_mass_g"],
                         labels={"bill_length_mm": "Bill length (mm)",
                                 "bill_depth_mm": "Bill depth (mm)", "species": "Species"},
                         title="Bill length vs bill depth")
        chart(fig, 430)
        insight("Each point is one penguin; the three species form three fairly distinct clusters.",
                "Pooled together, depth appears to fall as length rises — an artefact of mixing "
                "species (see Relationships).")

    st.markdown("#### Sex comparison")
    sx = df[df["sex"] != "Unknown"]
    if sx.empty:
        st.info("No observations with a recorded sex under the current filters.")
    else:
        mm = st.selectbox("Measurement", MEASURES, format_func=LABELS.get, index=3, key="sexm")
        fig = px.box(sx, x="species", y=mm, color="sex", color_discrete_map=SEX_COLORS,
                     category_orders={"species": SPECIES},
                     labels={"species": "Species", mm: LABELS[mm], "sex": "Recorded sex"},
                     title=f"{LABELS[mm]} by species and recorded sex")
        chart(fig)
        d = sx.groupby("sex")[mm].mean()
        if {"Male", "Female"} <= set(d.index):
            insight(f"On average males are {d['Male'] / d['Female'] - 1:+.1%} different from females "
                    f"on this measurement ({d['Male']:.1f} vs {d['Female']:.1f}).",
                    "Sex is recorded by the researchers; rows with unknown sex are excluded here only.")

# ================================================================== RELATIONSHIPS
elif page == "Relationships":
    hero("Relationships", "Correlation is descriptive: it never proves cause and effect.")
    corr = df[MEASURES].corr()
    l, r = st.columns([1, 1])
    with l:
        fig = px.imshow(corr.rename(index=LABELS, columns=LABELS), text_auto=".2f",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Pearson correlation matrix")
        chart(fig, 430)
    with r:
        pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
                 .rename("r").reset_index())
        pairs.columns = ["a", "b", "r"]
        best = pairs.loc[pairs["r"].abs().idxmax()]
        st.markdown("#### Strongest pair")
        st.metric(f"{LABELS[best['a']]}  ↔  {LABELS[best['b']]}", f"r = {best['r']:.3f}")
        insight(f"{LABELS[best['a']]} and {LABELS[best['b']]} are the most correlated pair "
                f"(r = {best['r']:.2f}).",
                "A high r says they move together, not that one causes the other.")
        st.markdown("#### Correlation: pooled vs within species")
        within = (df.groupby("species")[["flipper_length_mm", "body_mass_g"]]
                  .apply(lambda g: g["flipper_length_mm"].corr(g["body_mass_g"]))
                  .rename("r").round(3))
        pooled = df["flipper_length_mm"].corr(df["body_mass_g"])
        st.dataframe(pd.concat([pd.Series({"All (pooled)": round(pooled, 3)}), within])
                     .rename("Flipper ↔ mass r").to_frame(), width="stretch")

    fig = px.scatter(df, x="flipper_length_mm", y="body_mass_g", color="species",
                     color_discrete_map=SPECIES_COLORS, trendline="ols", opacity=0.8,
                     category_orders={"species": SPECIES},
                     hover_data=["island", "sex", "year"],
                     labels={"flipper_length_mm": "Flipper length (mm)",
                             "body_mass_g": "Body mass (g)", "species": "Species"},
                     title="Flipper length vs body mass (OLS trend per species)")
    chart(fig, 430)
    insight(f"Heavier penguins tend to have longer flippers (pooled r = {pooled:.2f}); "
            "the trend stays positive inside each species but is weaker.",
            "Pooled correlation is partly driven by between-species differences, and "
            "no causal direction can be inferred.")

# ================================================================== PREDICTION LAB
elif page == "Prediction Lab":
    hero("Prediction Lab", "A simple linear baseline versus the naive 'always predict the mean' model.")
    st.caption("Uses all cleaned observations (filters ignored) so results stay stable. "
               "Model: ordinary least squares (numpy).")
    c = st.columns([2, 1, 1])
    target = c[0].selectbox("Target to predict", MEASURES, index=3, format_func=LABELS.get)
    feats = st.multiselect("Predictors", [x for x in MEASURES if x != target],
                           default=[x for x in MEASURES if x != target][:1],
                           format_func=LABELS.get)
    use_sp = c[1].checkbox("Add species", value=False)
    test_size = c[2].slider("Test share", 10, 50, 25, step=5) / 100

    if not feats and not use_sp:
        st.info("Choose at least one predictor.")
    else:
        X = base[feats].copy().astype(float)
        if use_sp:
            X = pd.concat([X, pd.get_dummies(base["species"].astype(str), drop_first=True)
                          .astype(float)], axis=1)
        y = base[target].astype(float).to_numpy()
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X))
        n_test = int(len(X) * test_size)
        te, tr = idx[:n_test], idx[n_test:]
        A = np.c_[np.ones(len(X)), X.to_numpy()]
        beta, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
        pred = A @ beta
        naive = y[tr].mean()

        def metrics(ix, p):
            e = y[ix] - p
            ss = ((y[ix] - y[ix].mean()) ** 2).sum()
            return np.abs(e).mean(), np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / ss

        rows = []
        for name, ix in (("Train", tr), ("Test", te)):
            mae, rmse, r2 = metrics(ix, pred[ix])
            nmae = np.abs(y[ix] - naive).mean()
            rows.append({"Set": name, "Model MAE": round(mae, 2),
                         "Naive MAE": round(nmae, 2), "Model RMSE": round(rmse, 2),
                         "R²": round(r2, 3)})
        res = pd.DataFrame(rows)
        k = st.columns(3)
        te_row = res[res["Set"] == "Test"].iloc[0]
        k[0].metric("Test MAE (model)", f"{te_row['Model MAE']:.1f}",
                    f"{te_row['Model MAE'] - te_row['Naive MAE']:+.1f} vs naive", delta_color="inverse")
        k[1].metric("Test MAE (naive mean)", f"{te_row['Naive MAE']:.1f}")
        k[2].metric("Test R²", f"{te_row['R²']:.3f}")
        st.dataframe(res, width="stretch", hide_index=True)

        fig = go.Figure()
        fig.add_scatter(x=y[te], y=pred[te], mode="markers", name="Test set",
                        marker=dict(color="#3D6A8C", opacity=.75))
        lo, hi = float(y.min()), float(y.max())
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                        line=dict(dash="dash", color="#9AA7B2"))
        fig.update_layout(title="Actual vs predicted (test set)",
                          xaxis_title=f"Actual {LABELS[target]}",
                          yaxis_title=f"Predicted {LABELS[target]}")
        chart(fig)
        better = te_row["Model MAE"] < te_row["Naive MAE"]
        insight(f"The model {'beats' if better else 'does not beat'} the naive baseline on unseen data "
                f"(MAE {te_row['Model MAE']:.1f} vs {te_row['Naive MAE']:.1f}).",
                "Evaluating on the training data is misleading (optimistic); this is a "
                "descriptive baseline, not a validated predictive tool.")

# ================================================================== DATA QUALITY
elif page == "Data quality":
    hero("Data quality", "Five dimensions: completeness, uniqueness, validity, consistency, plausibility.")
    c = st.columns(4)
    c[0].metric("Original rows", len(raw_df))
    c[1].metric("Exact duplicates removed", len(raw_df) - len(dedup_df))
    c[2].metric("Rows kept for analysis", len(base))
    c[3].metric("Retention", f"{len(base) / len(raw_df):.1%}")

    miss = pd.DataFrame({"Missing": raw_df.isna().sum(),
                         "Missing %": (raw_df.isna().mean() * 100).round(2)}).reset_index()
    miss.columns = ["Variable", "Missing", "Missing %"]
    l, r = st.columns([1, 1])
    with l:
        fig = px.bar(miss.sort_values("Missing"), x="Missing", y="Variable", orientation="h",
                     text="Missing", title="Missing values per variable (original)")
        fig.update_traces(marker_color="#D98C3F")
        chart(fig, 340)
    with r:
        # Outlier screening (IQR rule) - flagged, never deleted
        out = []
        for k in MEASURES:
            q1, q3 = base[k].quantile([.25, .75])
            i = q3 - q1
            n = int(((base[k] < q1 - 1.5 * i) | (base[k] > q3 + 1.5 * i)).sum())
            out.append({"Variable": LABELS[k], "Min": base[k].min(), "Max": base[k].max(),
                        "IQR outliers (kept)": n})
        st.markdown("**Validity & plausibility (IQR rule, outliers are flagged not removed)**")
        st.dataframe(pd.DataFrame(out), width="stretch", hide_index=True)

    insight(f"Only {int(raw_df.isna().sum().sum())} missing cells overall: 2 penguins have no "
            f"measurements at all, and {int(raw_df['sex'].isna().sum())} have no recorded sex.",
            "Missingness may not be random (e.g. animals that could not be sexed); "
            "dropping rows could bias results slightly.")

    st.markdown("#### Quality diagnostic")
    st.dataframe(pd.DataFrame([
        ["Completeness", "Missing values in 5 columns", "Rows without measurements dropped; unknown sex kept as 'Unknown'"],
        ["Uniqueness", f"{len(raw_df) - len(dedup_df)} exact duplicate rows", "Nothing to remove"],
        ["Validity", "All measurements within plausible physical ranges", "No correction"],
        ["Consistency", "Species/island/sex labels consistent; sex lower-cased in source", "Title-cased"],
        ["Plausibility", f"{sum(o['IQR outliers (kept)'] for o in out)} IQR outliers across the 4 measurements", "Kept (flagged, never deleted)"],
    ], columns=["Dimension", "Finding", "Treatment"]), width="stretch", hide_index=True)

# ================================================================== DICTIONARY & LOG
elif page == "Dictionary & cleaning log":
    hero("Data dictionary & cleaning log", "Reference documents of the project (exportable as CSV).")
    pct = (raw_df.isna().mean() * 100).round(1)
    dico = pd.DataFrame([
        ["species", "Penguin species", "Categorical nominal", "—", "Adelie, Chinstrap, Gentoo", pct["species"], "Target group — useful"],
        ["island", "Island of observation (Palmer Archipelago)", "Categorical nominal", "—", "Biscoe, Dream, Torgersen", pct["island"], "Confounded with species — monitor"],
        ["bill_length_mm", "Culmen (bill) length", "Numeric continuous", "mm", f"{raw_df.bill_length_mm.min()}–{raw_df.bill_length_mm.max()}", pct["bill_length_mm"], "Useful"],
        ["bill_depth_mm", "Culmen (bill) depth", "Numeric continuous", "mm", f"{raw_df.bill_depth_mm.min()}–{raw_df.bill_depth_mm.max()}", pct["bill_depth_mm"], "Useful"],
        ["flipper_length_mm", "Flipper length", "Numeric discrete (integer)", "mm", f"{raw_df.flipper_length_mm.min():.0f}–{raw_df.flipper_length_mm.max():.0f}", pct["flipper_length_mm"], "Useful"],
        ["body_mass_g", "Body mass", "Numeric discrete (rounded)", "g", f"{raw_df.body_mass_g.min():.0f}–{raw_df.body_mass_g.max():.0f}", pct["body_mass_g"], "Useful"],
        ["sex", "Recorded sex", "Categorical nominal", "—", "female, male", pct["sex"], "Monitor: gaps; field-determined"],
        ["year", "Study year", "Numeric discrete (date)", "year", "2007, 2008, 2009", pct["year"], "Monitor: only 3 years"],
        ["body_mass_kg", "Derived: body mass in kg", "Numeric continuous", "kg", "—", 0, "Derived"],
        ["bill_ratio", "Derived: bill length / bill depth", "Numeric continuous", "ratio", "—", 0, "Derived"],
    ], columns=["Variable", "Description", "Type", "Unit", "Values / range",
                "Missing (%)", "Usefulness / remarks"])
    st.markdown("#### Data dictionary")
    st.dataframe(dico, width="stretch", hide_index=True)
    st.download_button("⬇ Download dictionary (CSV)", dico.to_csv(index=False).encode(),
                       "data_dictionary.csv", "text/csv")

    n_out = 0
    for k in MEASURES:
        q1, q3 = base[k].quantile([.25, .75])
        n_out += int(((base[k] < q1 - 1.5 * (q3 - q1)) | (base[k] > q3 + 1.5 * (q3 - q1))).sum())
    log = pd.DataFrame([
        ["Exact duplicates", "all", len(raw_df) - len(dedup_df), "Delete (none found)", "No information lost"],
        ["Missing measurements", "bill_*, flipper, mass", len(dedup_df) - len(base), "Delete rows", "Rows have no measurements at all; imputing would invent data"],
        ["Missing sex", "sex", int(base["sex"].eq("Unknown").sum()), "Keep, label 'Unknown'", "Excluded only from sex comparisons"],
        ["Inconsistent case", "sex", len(base), "Correct (title case)", "Consistent labels"],
        ["Outliers (IQR)", "measurements", n_out, "Keep (flag only)", "IQR flags do not prove errors"],
        ["Derived variables", "body_mass_kg, bill_ratio", len(base), "Create", "Readability and bill-shape analysis"],
    ], columns=["Problem", "Column(s)", "Rows", "Decision", "Justification"])
    log["Rows"] = log["Rows"].astype(str)
    st.markdown("#### Cleaning log")
    st.dataframe(log, width="stretch", hide_index=True)
    st.download_button("⬇ Download cleaning log (CSV)", log.to_csv(index=False).encode(),
                       "cleaning_log.csv", "text/csv")

# ================================================================== CONCLUSIONS
else:
    hero("Conclusions & limits", "Answer to the main question, caveats and ethics.")
    r_all = base["flipper_length_mm"].corr(base["body_mass_g"])
    g = base.groupby("species", observed=True)["body_mass_g"].mean()
    st.markdown(f"""
#### Answer to the main question
- The three species are clearly distinguishable by combining measurements: Gentoo is the heaviest
  (mean {g['Gentoo']:,.0f} g vs Adelie {g['Adelie']:,.0f} g, Chinstrap {g['Chinstrap']:,.0f} g).
- Flipper length and body mass are strongly correlated (pooled r = {r_all:.2f}), weaker within each species.
- Adelie and Chinstrap overlap on mass; bill measurements separate them better.
- Retained {len(base)} of {len(raw_df)} rows ({len(base) / len(raw_df):.1%}).

#### Dataset limits
- Small sample (344 rows), 3 years, one archipelago; observational data, not a random sample.
- Island and species are strongly confounded.
- Sex is missing for 11 birds and recorded by field researchers.

#### Analysis limits
- Complete-case analysis may bias results if missingness is not random.
- Pearson r measures linear association only; no causality.
- The Prediction Lab model is a simple baseline with a single random split.

#### Ethics
- No personal data; wildlife data collected under research permits (CC0 license).
- Results should not be generalised to other populations or used for conservation decisions without expert validation.

#### Next steps
More years/colonies, cross-validation, classification (species) and uncertainty intervals.

**Source & license:** Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins* R package — CC0.
Original data: Gorman KB, Williams TD, Fraser WR (2014), PLoS ONE 9(3): e90081.
""")
