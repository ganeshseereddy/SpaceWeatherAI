from archive_v1.preprocessing import DataPreprocessor

processor = DataPreprocessor(
    "data/raw/sample_space_weather.csv"
)

processor.run(
    "data/processed/processed_space_weather.csv"
)