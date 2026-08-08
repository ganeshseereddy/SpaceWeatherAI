from archive_v1.data_loader import SpaceWeatherDataLoader

loader = SpaceWeatherDataLoader(
    "data/external/electron_flux.csv"
)

df = loader.load()

print(df.head())