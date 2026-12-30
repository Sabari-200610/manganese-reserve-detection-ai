"""Generate Google Earth KML and manual review CSV template for strict-set QA."""

import xml.etree.ElementTree as ET
from xml.dom import minidom

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR, RESULTS_DIR


def build_kml(positives: pd.DataFrame, negatives: pd.DataFrame, output_path) -> None:
    """Write a Google Earth KML with red positives folder and blue negatives folder."""
    kml = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    doc = ET.SubElement(kml, "Document")
    ET.SubElement(doc, "name").text = "Manganese Strict Set Review"

    # KML colors are aabbggrr
    for style_id, kml_color in [("posStyle", "ff0000ff"), ("negStyle", "ffff0000")]:
        style = ET.SubElement(doc, "Style", id=style_id)
        icon_style = ET.SubElement(style, "IconStyle")
        ET.SubElement(icon_style, "color").text = kml_color
        ET.SubElement(icon_style, "scale").text = "1.0"
        icon = ET.SubElement(icon_style, "Icon")
        ET.SubElement(icon, "href").text = "http://maps.google.com/mapfiles/kml/paddle/wht-blank.png"

    def add_folder(folder_name: str, df: pd.DataFrame, style_url: str) -> None:
        folder = ET.SubElement(doc, "Folder")
        ET.SubElement(folder, "name").text = folder_name
        for _, row in df.iterrows():
            pm = ET.SubElement(folder, "Placemark")
            ET.SubElement(pm, "name").text = str(row["name"])
            ET.SubElement(pm, "styleUrl").text = style_url
            desc = (
                f"Name: {row['name']}\n"
                f"DEV_STAT: {row['DEV_STAT']}\n"
                f"Source: {row['source']}\n"
                f"Lon/Lat: {float(row['lon']):.5f}, {float(row['lat']):.5f}"
            )
            ET.SubElement(pm, "description").text = desc
            pt = ET.SubElement(pm, "Point")
            ET.SubElement(pt, "coordinates").text = f"{float(row['lon'])},{float(row['lat'])},0"

    add_folder(f"Strict Positives ({len(positives)})", positives, "#posStyle")
    add_folder(f"Strict Negatives - Chips Sample ({len(negatives)})", negatives, "#negStyle")

    xml_str = minidom.parseString(ET.tostring(kml, encoding="utf-8")).toprettyxml(indent="  ")
    output_path.write_text(xml_str, encoding="utf-8")


def main() -> None:
    """Export results/strict_positives.kml and results/manual_review.csv."""
    strict_lbl = pd.read_csv(RAW_DATA_DIR / "labels_strict.csv")
    feat_df = pd.read_csv(PROCESSED_DATA_DIR / "features.csv")

    strict_lbl["lon_r"] = strict_lbl["lon"].round(7)
    strict_lbl["lat_r"] = strict_lbl["lat"].round(7)
    feat_df["lon_r"] = feat_df["lon"].round(7)
    feat_df["lat_r"] = feat_df["lat"].round(7)
    merged = strict_lbl.merge(feat_df[["lon_r", "lat_r"]].drop_duplicates(), on=["lon_r", "lat_r"], how="inner")

    positives = strict_lbl[strict_lbl["label"] == 1].copy().reset_index(drop=True)
    negatives = (
        merged[merged["label"] == 0]
        .sample(n=min(15, int((merged["label"] == 0).sum())), random_state=RANDOM_SEED)
        .copy()
        .reset_index(drop=True)
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    kml_path = RESULTS_DIR / "strict_positives.kml"
    build_kml(positives, negatives, kml_path)
    print(f"Saved KML ({len(positives)} positives, {len(negatives)} negatives) to {kml_path}")

    review_df = pd.DataFrame(
        {
            "name": positives["name"],
            "lon": positives["lon"],
            "lat": positives["lat"],
            "DEV_STAT": positives["DEV_STAT"],
            "source": positives["source"],
            "bucket": "",
            "pit_lon": "",
            "pit_lat": "",
            "mining_type": "",
            "notes": "",
        }
    )
    csv_path = RESULTS_DIR / "manual_review.csv"
    review_df.to_csv(csv_path, index=False)
    print(f"Saved manual review template ({len(review_df)} rows) to {csv_path}")


if __name__ == "__main__":
    main()
