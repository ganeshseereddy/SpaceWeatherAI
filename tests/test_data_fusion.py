from archive_v1.data_fusion import DataFusion

fusion = DataFusion()

fusion.load_dataset(
    "electron",
    "data/raw/electron_flux.csv"
)

fusion.load_dataset(
    "solar",
    "data/raw/solar_wind.csv"
)

fusion.load_dataset(
    "kp",
    "data/raw/kp_index.csv"
)

fusion.load_dataset(
    "dst",
    "data/raw/dst_index.csv"
)

merged = fusion.merge()

fusion.save(merged)

print(merged.head())