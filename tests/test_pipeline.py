from archive_v1.data_pipeline import SpaceWeatherPipeline

pipeline = SpaceWeatherPipeline(
    "data/raw/space_weather.csv"
)

pipeline.run()