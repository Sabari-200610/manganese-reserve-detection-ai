# Project Overview

## Background on Manganese

Manganese (Mn) is a transition metal and one of the most widely used industrial minerals globally. In nature, it occurs primarily as oxide, carbonate, and silicate minerals—such as pyrolusite, psilomelane, cryptomelane, and rhodochrosite—often associated with iron formations and lateritic or sedimentary host rocks. In India, major manganese ore belts include the Odisha (Keonjhar–Sundergarh), Madhya Pradesh–Maharashtra, Karnataka, and Andhra Pradesh regions.

## Why Manganese Matters for Steel

Roughly 90% of global manganese consumption is tied to steelmaking, where it acts as an irreplaceable deoxidizer, desulfurizer, and alloying agent:

- **Deoxidation & Desulfurization**: Manganese removes oxygen and sulfur impurities during steel refining, preventing brittleness during hot rolling.
- **Strength & Toughness**: As an alloying element (ferromanganese and silicomanganese), it improves tensile strength, wear resistance, and hardenability.
- **Infrastructure & Energy Transition**: Beyond conventional construction and automotive steels, high-purity manganese sulfate is increasingly used in lithium-ion battery cathodes (e.g., NMC and LMFP chemistries).

## India's Import Dependence & Production Shortfall

India holds significant manganese ore resources, yet domestic production has struggled to keep pace with expanding crude steel capacity and ferroalloy demand:

- Domestic annual manganese ore production: `TODO: add figure from Indian Minerals Yearbook`
- Domestic annual manganese ore consumption / demand: `TODO: add figure from Indian Minerals Yearbook`
- Annual manganese ore imports and import share: `TODO: add figure from Indian Minerals Yearbook`
- Odisha (including the Keonjhar–Sundergarh belt) share of national reserves/production: `TODO: add figure from Indian Minerals Yearbook`

Closing this production-vs-demand gap requires both policy/operational improvements at existing mines and faster identification of new prospective zones for detailed exploration.

## How Remote Sensing Detects Mineral Signatures

Spaceborne multispectral sensors measure reflected solar radiation across visible, near-infrared (VNIR), and shortwave-infrared (SWIR) wavelengths. Hydrothermal alteration, weathering, and supergene enrichment associated with manganese and iron-manganese mineralization alter the mineralogical composition of surface rocks and soils:

- **Iron Oxides & Hydroxides**: Ferric ($\text{Fe}^{3+}$) and ferrous ($\text{Fe}^{2+}$) iron minerals exhibit characteristic absorption features in the visible and near-infrared regions, enabling detection via band ratios.
- **Clay & Hydroxyl Minerals**: Alteration minerals (e.g., kaolinite, illite, sericite) produce diagnostic absorption features in the SWIR region (~2.1–2.4 µm), captured by Sentinel-2 SWIR bands and ASTER.
- **Terrain & Geomorphology**: Supergene and lateritic manganese deposits often correlate with specific elevation bands, plateau surfaces, and slope regimes that can be quantified from SRTM digital elevation models.
- **Vegetation Masking**: Because dense vegetation obscures rock/soil reflectance, indices such as NDVI help weight or mask heavily vegetated pixels during analysis.

By combining these spectral and topographic indicators with known deposit coordinates, machine learning models can learn multi-dimensional signatures of mineralization and generalize across the broader ~50 × 50 km study belt.
