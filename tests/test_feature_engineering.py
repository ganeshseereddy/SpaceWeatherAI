from archive_v1.feature_engineering import FeatureEngineer

engineer = FeatureEngineer(
    "data/processed/processed_space_weather.csv"
)

engineer.run()