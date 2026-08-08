import os
import requests


class DataDownloader:

    def __init__(self):

        self.output_folder = "data/external"

        os.makedirs(
            self.output_folder,
            exist_ok=True
        )

    def download(self, url, filename):

        print(f"Downloading {filename}...")

        response = requests.get(url)

        response.raise_for_status()

        filepath = os.path.join(
            self.output_folder,
            filename
        )

        with open(filepath, "wb") as f:
            f.write(response.content)

        print(f"Saved -> {filepath}")


if __name__ == "__main__":

    downloader = DataDownloader()

    # Replace with the actual NOAA/NASA dataset URLs you choose
    datasets = [
        (
            "https://example.com/electron_flux.csv",
            "electron_flux.csv"
        )
    ]

    for url, filename in datasets:
        downloader.download(url, filename)