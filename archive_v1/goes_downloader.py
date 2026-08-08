import requests
import pandas as pd


URL = "https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-1-day.json"

OUTPUT = "data/raw/goes_electron.csv"


def download():

    print("Downloading GOES Electron Flux...")

    response = requests.get(URL, timeout=30)

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data)

    print(df.head())

    df.to_csv(
        OUTPUT,
        index=False
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":

    download()