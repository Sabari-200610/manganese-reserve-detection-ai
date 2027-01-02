"""Streamlit dashboard presenting manganese prospectivity pilot results."""

from pathlib import Path
import re

import folium
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_csv_safe(path: Path) -> pd.DataFrame | None:
    """Load a CSV file or show a Streamlit warning if missing."""
    if not path.exists():
        st.warning(f"Missing file: `{path.relative_to(PROJECT_ROOT)}`")
        return None
    return pd.read_csv(path)


def load_text_safe(path: Path) -> str | None:
    """Load a text/markdown file or show a Streamlit warning if missing."""
    if not path.exists():
        st.warning(f"Missing file: `{path.relative_to(PROJECT_ROOT)}`")
        return None
    return path.read_text(encoding="utf-8")


def extract_md_section(md_text: str, heading_prefix: str) -> str:
    """Extract a markdown section starting with heading_prefix up to the next ## heading."""
    lines = md_text.splitlines()
    captured: list[str] = []
    in_sec = False
    for line in lines:
        if line.startswith("## ") and in_sec:
            break
        if line.startswith(heading_prefix):
            in_sec = True
        if in_sec:
            captured.append(line)
    return "\n".join(captured).strip()


def render_overview() -> None:
    """Tab 1: Overview, problem statement, pipeline diagram, and project status."""
    st.header("Overview")
    st.markdown(
        """
**Problem Statement:** India depends heavily on imported high-grade manganese ore to meet
steelmaking and battery-material demand (**TODO: add figure from Indian Minerals Yearbook**).
Conventional mineral exploration across forested and hilly belts is slow and expensive
(**TODO: add figure from Indian Minerals Yearbook**). This pilot evaluates whether freely
available Sentinel-2 optical/SWIR imagery and SRTM terrain data can flag candidate
mining-disturbed ground across India and the Keonjhar–Sundergarh belt in Odisha.
        """
    )

    st.subheader("Pipeline")
    st.graphviz_chart(
        """
        digraph pipeline {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#f0f4f8", fontname="Helvetica"];
            A [label="1. MRDS & Parivesh\\nLabels"];
            B [label="2. Manual Pit\\nReview & WorldCover"];
            C [label="3. Sentinel-2 & SRTM\\nFeature Extraction"];
            D [label="4. Nested GroupKFold\\n& Permutation Test"];
            E [label="5. Candidate Disturbed-\\nGround Map (Odisha)"];
            A -> B -> C -> D -> E;
        }
        """
    )

    st.subheader("Project Status")
    labels_df = load_csv_safe(RAW_DIR / "labels_reviewed_clean.csv")
    if labels_df is None:
        labels_df = load_csv_safe(RAW_DIR / "labels_reviewed.csv")
    nested_df = load_csv_safe(RESULTS_DIR / "nested_cv_metrics.csv")

    cols = st.columns(3)
    if labels_df is not None:
        n_pos = int((labels_df["label"] == 1).sum())
        n_neg = int((labels_df["label"] == 0).sum())
        n_grp = int(labels_df["group_id"].nunique())
        cols[0].metric("Cleaned Labels (Pos / Neg)", f"{n_pos} / {n_neg}")
        cols[1].metric("Spatial Groups (0.5°)", f"{n_grp}")
    if nested_df is not None and not nested_df.empty:
        best_r300 = nested_df[nested_df["radius"] == "r300"].sort_values("auc_mean", ascending=False).iloc[0]
        cols[2].metric(
            f"Best Nested CV AUC ({best_r300['model']}, k={best_r300['k']})",
            f"{best_r300['auc_mean']:.4f} ± {best_r300['auc_std']:.4f}",
        )


def render_how_it_works() -> None:
    """Tab 2: Step-by-step pipeline scripts and extracted features."""
    st.header("How It Works")
    st.markdown(
        """
1. **`src/fetch_mrds_india.py`**: Queries the USGS MRDS Compact Version ArcGIS REST service across India and filters records containing exact token `MN` in `CODE_LIST`.
2. **`src/build_labels.py`**: Merges verified Parivesh mines with India-only, non-area-level MRDS `Producer`/`Past Producer` records, deduplicates within `DEDUPE_KM`, and samples region-matched random background negatives (`0.5°` spatial `group_id`).
3. **`src/feature_extraction.py`**: Extracts Sentinel-2 SR Harmonized (`COPERNICUS/S2_SR_HARMONIZED`, `2025-11-01` to `2026-03-31`, cloud `< 20%`, SCL cloud/shadow masked) median composite bands, mineral ratios, NDVI, and SRTM elevation/slope at `300 m` and `1000 m` buffers (`20 m` scale).
4. **`src/train_model.py`**: Runs 5-fold `GroupKFold` baseline evaluation (`RandomForest`, `XGBoost`, `LogisticRegression`) and Leave-One-Group-Out checks.
5. **`src/diagnostics.py`**: Computes univariate ROC-AUC, Mann-Whitney U tests, paired within-group tests, concentric distance-ring profiles, and 2 km × 2 km Sentinel-2 true-color review chips.
6. **`src/relabel_and_retrain.py` & `src/final_model.py`**: Applies manual Google Earth pit-coordinate corrections (`results/manual_review.csv`), cleans negatives against `ESA/WorldCover/v200` (excluding water class `80` and built-up class `50`), runs 20×5-fold nested `StratifiedGroupKFold` CV + 200 within-group permutations, and predicts the `100 m` Odisha candidate map.
        """
    )

    st.subheader("Features Used")
    feat_df = load_csv_safe(PROC_DIR / "features_reviewed_clean.csv")
    if feat_df is None:
        feat_df = load_csv_safe(PROC_DIR / "features_reviewed.csv")
    if feat_df is None:
        feat_df = load_csv_safe(PROC_DIR / "features.csv")
    if feat_df is not None:
        fcols = [c for c in feat_df.columns if c.endswith("_r300") or c.endswith("_r1000")]
        st.write(f"Total extracted features: **{len(fcols)}**")
        r300_cols = [c for c in fcols if c.endswith("_r300")]
        r1000_cols = [c for c in fcols if c.endswith("_r1000")]
        c1, c2 = st.columns(2)
        c1.markdown("**Primary (`r300`, 300 m buffer)**\n" + "\n".join(f"- `{c}`" for c in r300_cols))
        c2.markdown("**Secondary (`r1000`, 1000 m buffer)**\n" + "\n".join(f"- `{c}`" for c in r1000_cols))


def render_labels() -> None:
    """Tab 3: Folium map from labels_reviewed.csv, positives table with review_status & bucket."""
    st.header("Labels & Manual Review")
    labels_df = load_csv_safe(RAW_DIR / "labels_reviewed.csv")
    review_df = load_csv_safe(RESULTS_DIR / "manual_review.csv")
    if labels_df is None:
        return

    m = folium.Map(
        location=[float(labels_df["lat"].mean()), float(labels_df["lon"].mean())],
        zoom_start=5,
        tiles=None,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite (Esri)",
    ).add_to(m)
    folium.TileLayer("cartodbpositron", name="CartoDB Positron").add_to(m)
    for _, row in labels_df.iterrows():
        is_pos = int(row["label"]) == 1
        color = "red" if is_pos else "blue"
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=6 if is_pos else 4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=f"{row['name']} | label={row['label']} | {row.get('review_status', '')}",
        ).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, width=None, height=480, returned_objects=[])

    pos_df = labels_df[labels_df["label"] == 1].copy()
    if review_df is not None:
        rev_cols = review_df[["name", "bucket", "mining_type", "notes"]].drop_duplicates("name")
        pos_df = pos_df.merge(rev_cols, on="name", how="left")

    st.subheader("Counts by Status")
    c1, c2 = st.columns(2)
    c1.write("**By `review_status`**")
    c1.dataframe(pos_df["review_status"].value_counts().rename_axis("review_status").reset_index(name="count"), use_container_width=True)
    if "bucket" in pos_df.columns:
        c2.write("**By `bucket`**")
        bkt_counts = pos_df["bucket"].fillna("(empty)").astype(str).replace("", "(empty)").value_counts()
        c2.dataframe(bkt_counts.rename_axis("bucket").reset_index(name="count"), use_container_width=True)

    st.subheader("Reviewed Positives Table")
    show_cols = [c for c in ["name", "lon", "lat", "DEV_STAT", "source", "group_id", "review_status", "bucket", "mining_type"] if c in pos_df.columns]
    st.dataframe(pos_df[show_cols], use_container_width=True)


def render_model_results() -> None:
    """Tab 4: Nested CV, reviewed metrics, comparison, permutation test, and existing charts."""
    st.header("Model Results")

    st.subheader("Nested Cross-Validation (20 Repeats × 5-Fold StratifiedGroupKFold)")
    nested_df = load_csv_safe(RESULTS_DIR / "nested_cv_metrics.csv")
    if nested_df is not None:
        st.dataframe(nested_df, use_container_width=True)

    st.subheader("Permutation Test Result")
    report_md = load_text_safe(RESULTS_DIR / "final_report.md")
    if report_md is not None:
        perm_sec = extract_md_section(report_md, "## 3. Permutation Test")
        if perm_sec:
            st.markdown(perm_sec)
        else:
            st.warning("Permutation test section not found in `results/final_report.md`.")

    st.subheader("Reviewed Non-Nested Baseline (`results/metrics_reviewed.csv`)")
    rev_df = load_csv_safe(RESULTS_DIR / "metrics_reviewed.csv")
    if rev_df is not None:
        st.dataframe(rev_df, use_container_width=True)

    st.subheader("Baseline vs Reviewed Comparison (`results/comparison.md`)")
    comp_md = load_text_safe(RESULTS_DIR / "comparison.md")
    if comp_md is not None:
        st.markdown(comp_md)

    st.subheader("Diagnostic & Baseline Charts")
    charts = [
        ("ROC Curve (Baseline Strict Set)", RESULTS_DIR / "roc_curve.png"),
        ("Feature Importance (Baseline Strict Set)", RESULTS_DIR / "feature_importance.png"),
        ("Top 15 Univariate Features (Strict Set)", RESULTS_DIR / "univariate_top.png"),
        ("Distance-Ring Profiles (NDVI & B11)", RESULTS_DIR / "ring_profiles.png"),
    ]
    for title, cpath in charts:
        if cpath.exists():
            st.markdown(f"**{title}**")
            st.image(str(cpath))
        else:
            st.warning(f"Missing chart: `{cpath.relative_to(PROJECT_ROOT)}`")


def render_candidate_map() -> None:
    """Tab 5: Embed disturbed_ground_map.html with PNG fallback and caption."""
    st.header("Candidate Map")
    st.caption("Candidate mining-disturbed ground - not a manganese reserve map")
    st.markdown(
        "Warmer colors (yellow to red) indicate higher model probability of surface mining-disturbed "
        "ground within a 300 m neighborhood, with water and built-up pixels masked out. "
        "Because iron mines, quarries, and bare earth produce similar spectral texture, highlighted "
        "zones require geological and field verification rather than being interpreted as manganese reserves."
    )

    html_path = RESULTS_DIR / "disturbed_ground_map.html"
    png_path = RESULTS_DIR / "disturbed_ground_map.png"

    if html_path.exists():
        components.html(html_path.read_text(encoding="utf-8"), height=700, scrolling=True)
    else:
        st.warning(f"Missing file: `{html_path.relative_to(PROJECT_ROOT)}`")

    if png_path.exists():
        with st.expander("Static Map Fallback (`results/disturbed_ground_map.png`)", expanded=not html_path.exists()):
            st.image(str(png_path))
    elif not html_path.exists():
        st.warning(f"Missing file: `{png_path.relative_to(PROJECT_ROOT)}`")


def render_limitations() -> None:
    """Tab 6: Real caveats read from results/final_report.md."""
    st.header("Limitations & Caveats")
    report_md = load_text_safe(RESULTS_DIR / "final_report.md")
    if report_md is not None:
        caveats_sec = extract_md_section(report_md, "## Caveats & Scope")
        if caveats_sec:
            st.markdown(caveats_sec)
        else:
            st.warning("Caveats section not found in `results/final_report.md`.")


def main() -> None:
    """Render the multi-tab Streamlit dashboard."""
    st.set_page_config(page_title="Manganese Reserve Detection AI", layout="wide")
    st.title("Manganese Prospectivity & Disturbed-Ground Pilot Dashboard")

    tabs = st.tabs(
        ["Overview", "How it works", "Labels", "Model results", "Candidate map", "Limitations"]
    )
    with tabs[0]:
        render_overview()
    with tabs[1]:
        render_how_it_works()
    with tabs[2]:
        render_labels()
    with tabs[3]:
        render_model_results()
    with tabs[4]:
        render_candidate_map()
    with tabs[5]:
        render_limitations()


if __name__ == "__main__":
    main()
