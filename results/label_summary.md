# Label Generation Summary

## Dataset Counts
- **Training positives**: 98
  - By confidence: {'medium': 96, 'high': 2}
  - By source: {'mrds_india': 96, 'IBM MCDR report (UTM 45N converted)': 1, 'SEIAA Odisha EC documents': 1}
- **Low-confidence MRDS rows (excluded from labels.csv)**: 19
- **Negatives (`random_background`)**: 98
- **Distinct spatial groups (`0.5°` grid)**: 30
- **Training positives inside Odisha study bbox (85.0, 21.5, 85.8, 22.1)**: 4
- **MRDS generic/state-level rows dropped**: 10
- **Near-duplicates removed within 1 km**: 18

## Warnings
- None

## Caveats
- Pooled India-wide training with region-matched negatives (`+/- 0.4°` window around each positive).
- USGS MRDS has limited coverage across India compared to national geological surveys.
- Random background negatives could occasionally land on unmapped manganese deposits.
- All points require visual verification against satellite imagery before final modeling.

## Training Positives

| # | Name | Source | Confidence | Lon | Lat |
|---:|---|---|---|---:|---:|
| 1 | Katasahi Q1 | IBM MCDR report (UTM 45N converted) | high | 85.31859 | 21.95803 |
| 2 | Patamunda | SEIAA Odisha EC documents | high | 85.30797 | 21.87017 |
| 3 | Adilabad | mrds_india | medium | 79.61656 | 22.88286 |
| 4 | Agarware | mrds_india | medium | 80.20867 | 21.87447 |
| 5 | Amatola | mrds_india | medium | 80.11701 | 21.76615 |
| 6 | Baihar | mrds_india | medium | 80.56700 | 22.04945 |
| 7 | Balapur Hamesha Mine | mrds_india | medium | 76.60043 | 20.80957 |
| 8 | Balapur/Hamesha | mrds_india | medium | 79.70035 | 21.54950 |
| 9 | Banjari | mrds_india | medium | 80.31701 | 21.88280 |
| 10 | Banjartola | mrds_india | medium | 80.27534 | 21.95779 |
| 11 | Barbaspur | mrds_india | medium | 80.10867 | 21.79947 |
| 12 | Barbil | mrds_india | medium | 85.35020 | 22.11614 |
| 13 | Behrai | mrds_india | medium | 80.13367 | 21.84947 |
| 14 | Beldongri | mrds_india | medium | 79.30036 | 21.34951 |
| 15 | Bhandarbori Mine | mrds_india | medium | 79.45036 | 21.39951 |
| 16 | Bhandi Dhundan. | mrds_india | medium | 73.33391 | 34.29855 |
| 17 | Bharweli | mrds_india | medium | 80.18367 | 21.81614 |
| 18 | Bharweli | mrds_india | medium | 80.23367 | 21.83280 |
| 19 | Bhutuda Mine | mrds_india | medium | 84.50478 | 20.56599 |
| 20 | Birsola | mrds_india | medium | 80.11701 | 21.87447 |
| 21 | Cape Gadani | mrds_india | medium | 69.38662 | 29.96588 |
| 22 | Cavarem | mrds_india | medium | 74.14215 | 15.12510 |
| 23 | Chaibasa Area | mrds_india | medium | 85.81019 | 22.54940 |
| 24 | Chatera | mrds_india | medium | 80.13367 | 21.86614 |
| 25 | Chiklajhori | mrds_india | medium | 80.40033 | 21.94946 |
| 26 | Chorbaoli-Muknapur Manganese Ore | mrds_india | medium | 79.31036 | 21.47950 |
| 27 | Dhapera | mrds_india | medium | 80.16284 | 21.89114 |
| 28 | Dhapewata | mrds_india | medium | 80.19201 | 21.89114 |
| 29 | Dongargaon | mrds_india | medium | 80.08367 | 21.71615 |
| 30 | Ekodi | mrds_india | medium | 80.14201 | 21.79114 |
| 31 | Enkatola | mrds_india | medium | 80.16701 | 21.36618 |
| 32 | Galdanian | mrds_india | medium | 73.31725 | 34.26522 |
| 33 | Gaonajhola | mrds_india | medium | 80.36701 | 22.00778 |
| 34 | Garbham | mrds_india | medium | 79.58501 | 16.60541 |
| 35 | Garra | mrds_india | medium | 80.15034 | 21.79947 |
| 36 | Ghondi | mrds_india | medium | 80.41700 | 21.91613 |
| 37 | Ghura Gali | mrds_india | medium | 73.46725 | 34.29855 |
| 38 | Goguldoho Mines: Western and East | mrds_india | medium | 79.43036 | 21.40951 |
| 39 | Gongalpara | mrds_india | medium | 80.30034 | 21.89946 |
| 40 | Gulla Hurki | mrds_india | medium | 79.99202 | 21.87864 |
| 41 | Gumgaon | mrds_india | medium | 78.98367 | 21.39951 |
| 42 | Hirapur | mrds_india | medium | 80.24201 | 21.84947 |
| 43 | Hirmutola | mrds_india | medium | 80.13367 | 21.98279 |
| 44 | Hopong | mrds_india | medium | 97.23321 | 20.74956 |
| 45 | Jagantola and Ghondi Mines | mrds_india | medium | 80.26034 | 21.94946 |
| 46 | Jamunjhola | mrds_india | medium | 80.23784 | 21.92168 |
| 47 | Janapalacheruvu Deposit | mrds_india | medium | 79.15035 | 15.46006 |
| 48 | Junewani Mines Area:  Junewani Mi | mrds_india | medium | 79.26036 | 21.47950 |
| 49 | Kajlidongri | mrds_india | medium | 74.51716 | 22.94939 |
| 50 | Kalaparbat Mine | mrds_india | medium | 85.30020 | 22.29942 |
| 51 | Kanatola | mrds_india | medium | 80.35034 | 21.87447 |
| 52 | Kanavehalli Group Deposits | mrds_india | medium | 76.55042 | 15.08010 |
| 53 | Katangi | mrds_india | medium | 79.80035 | 21.76615 |
| 54 | Kategaon | mrds_india | medium | 80.15867 | 21.99113 |
| 55 | Keonjhar Mn Deposits | mrds_india | medium | 85.41020 | 22.02944 |
| 56 | Kera | mrds_india | medium | 80.11701 | 21.74948 |
| 57 | Khara | mrds_india | medium | 80.26701 | 21.96613 |
| 58 | Killa | mrds_india | medium | 73.50058 | 34.36521 |
| 59 | Kokma | mrds_india | medium | 80.26701 | 21.98279 |
| 60 | Kosmi | mrds_india | medium | 80.20867 | 21.79947 |
| 61 | Kot Pahar | mrds_india | medium | 80.40866 | 21.89114 |
| 62 | Kurthitola | mrds_india | medium | 80.25034 | 21.94946 |
| 63 | Laugur | mrds_india | medium | 80.35034 | 21.93279 |
| 64 | Maharashtra/Mahya Pradesh Area | mrds_india | medium | 79.00038 | 21.99947 |
| 65 | Mansar | mrds_india | medium | 79.26036 | 21.39951 |
| 66 | Miara | mrds_india | medium | 73.50058 | 34.43187 |
| 67 | Mudda Mines | mrds_india | medium | 79.41036 | 21.45950 |
| 68 | Naveli | mrds_india | medium | 74.16715 | 15.13343 |
| 69 | Naweoba | mrds_india | medium | 69.51734 | 31.34876 |
| 70 | Netravli | mrds_india | medium | 74.20881 | 15.08899 |
| 71 | Nishkal | mrds_india | medium | 83.21693 | 19.21637 |
| 72 | Orissa Deposits | mrds_india | medium | 85.66686 | 21.63281 |
| 73 | Peli | mrds_india | medium | 80.26701 | 21.86614 |
| 74 | Pindkapar | mrds_india | medium | 80.43366 | 21.98279 |
| 75 | Piparia | mrds_india | medium | 80.16701 | 21.74948 |
| 76 | Polwatur | mrds_india | medium | 80.29201 | 21.99947 |
| 77 | Rajpur | mrds_india | medium | 80.36701 | 21.98279 |
| 78 | Ramrama | mrds_india | medium | 79.94202 | 21.85503 |
| 79 | Rivona | mrds_india | medium | 74.10881 | 15.16676 |
| 80 | Salai-Ghoti Belt | mrds_india | medium | 79.43036 | 21.50950 |
| 81 | Salgini | mrds_india | medium | 74.25048 | 15.00844 |
| 82 | Salpa | mrds_india | medium | 80.35034 | 21.99947 |
| 83 | Samnapur | mrds_india | medium | 80.48366 | 21.96613 |
| 84 | Sandur | mrds_india | medium | 76.18530 | 14.68706 |
| 85 | Sanguem | mrds_india | medium | 74.16715 | 15.22509 |
| 86 | Singhbhum | mrds_india | medium | 87.99351 | 23.79167 |
| 87 | Sonpuri | mrds_india | medium | 80.46700 | 21.94946 |
| 88 | Tagaung Taung | mrds_india | medium | 96.18213 | 23.57292 |
| 89 | Talabori | mrds_india | medium | 80.31701 | 21.94946 |
| 90 | Thal | mrds_india | medium | 71.50063 | 33.66527 |
| 91 | Tirodi | mrds_india | medium | 79.75035 | 21.68278 |
| 92 | Titwa | mrds_india | medium | 80.13367 | 21.99529 |
| 93 | Ukwa | mrds_india | medium | 80.46033 | 21.95946 |
| 94 | Ukwa | mrds_india | medium | 80.46700 | 21.96613 |
| 95 | Verlem | mrds_india | medium | 74.25048 | 15.05010 |
| 96 | Viliena | mrds_india | medium | 74.25048 | 15.16676 |
| 97 | Waraseoni | mrds_india | medium | 80.04201 | 21.76615 |
| 98 | Waregaon Deposit | mrds_india | medium | 79.41036 | 21.32952 |
