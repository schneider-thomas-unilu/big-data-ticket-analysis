
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import time
import zipfile

# Project directory and download destination
# Go up two levels: preprocessing -> src -> project root
PROJECT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://files.consumerfinance.gov/f/documents/"

FILES = [
    "CCDB_Export_4_November_2022_through_August_2023.zip",
    "CCDB_Export_5_September_2023_through_March_2024.zip",
    "CCDB_Export_6_April_2024_through_July_2024.zip",
    "CCDB_Export_7_August_2024_through_October_2024.zip",
    "CCDB_Export_8_November_2024_through_December_2024.zip",
    "CCDB_Export_9_January_2025_through_February_2025.zip",
    "CCDB_Export_10_March_2025_through_April_2025.zip",
    "CCDB_Export_11_May_2025_through_June_2025.zip",
    "CCDB_Export_12_July_2025_through_August_2025.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_14_November_2025_through_December_2025.zip",
    "CCDB_Export_15_January_2026_through_February_2026.zip",
    "CCDB_Export_16_March_2026.zip",
    "CCDB_Export_17_April_2026.zip",
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_19_June_2026.zip",
    "CCDB_Export_20_July_2026.zip",
    "CCDB_Export_21_August_2026.zip",
]


def download_file(filename, retries=3):
    destination = RAW_DIR / filename
    temporary_file = RAW_DIR / f"{filename}.part"
    url = BASE_URL + filename

    # Skip an existing valid ZIP
    if destination.exists() and zipfile.is_zipfile(destination):
        print(f"Already downloaded: {filename}")
        return True

    for attempt in range(1, retries + 1):
        try:
            print(f"\nDownloading: {filename}")
            request = Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    ),
                    "Referer": (
                        "https://www.consumerfinance.gov/foia-requests/"
                        "foia-electronic-reading-room/"
                        "cfpb-consumer-complaint-database-narratives-archive/"
                    ),
                    "Accept": "application/zip,application/octet-stream,*/*",
                    "Accept-Language": "en-US,en;q=0.9",
                }
            )

            downloaded = 0

            with urlopen(request, timeout=120) as response:
                total = response.headers.get("Content-Length")
                total = int(total) if total else None

                with open(temporary_file, "wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break

                        output.write(chunk)
                        downloaded += len(chunk)

                        if total:
                            percent = downloaded / total * 100
                            print(
                                f"\rProgress: {percent:.1f}%",
                                end=""
                            )

            print()

            # Validate downloaded archive
            if not zipfile.is_zipfile(temporary_file):
                raise ValueError("Downloaded file is not a valid ZIP archive")

            temporary_file.replace(destination)

            size_mb = destination.stat().st_size / (1024 * 1024)
            print(f"Completed: {filename} ({size_mb:.1f} MB)")
            return True

        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            print(f"\nAttempt {attempt}/{retries} failed: {error}")

            if temporary_file.exists():
                temporary_file.unlink()

            if attempt < retries:
                time.sleep(5 * attempt)

    print(f"FAILED: {filename}")
    return False


def main():
    print(f"Download destination: {RAW_DIR}")
    print(f"Total ZIP files: {len(FILES)}")

    successful = 0
    failed = []

    for filename in FILES:
        if download_file(filename):
            successful += 1
        else:
            failed.append(filename)

    print("\n" + "=" * 50)
    print(f"Successful: {successful}/{len(FILES)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFiles that failed:")
        for filename in failed:
            print(f"- {filename}")
        print("\nRun the script again to retry missing files.")
    else:
        print("\nAll 18 ZIP files downloaded successfully!")


if __name__ == "__main__":
    main()
