from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

EXPECTED_HOST = "gin.g-node.org"
REPOSITORY_ROOT = "/NIN/V1_V4_1024_electrode_resting_state_data"
SRC_PREFIX = f"{REPOSITORY_ROOT}/src/master/data/"
RAW_PREFIX = f"{REPOSITORY_ROOT}/raw/master/data/"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a dataset file and preserve its path under data/."
    )
    parser.add_argument(
        "-file",
        "--file",
        dest="file_url",
        required=True,
        help="Full GIN file URL to download.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )
    return parser.parse_args()


def parse_file_url(file_url: str) -> tuple[str, Path]:
    parsed = urlparse(file_url)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must start with http:// or https://")
    if parsed.netloc != EXPECTED_HOST:
        raise ValueError(f"Only URLs from {EXPECTED_HOST} are supported")
    if parsed.path.startswith(SRC_PREFIX):
        relative_path = parsed.path.removeprefix(SRC_PREFIX)
        download_url = parsed._replace(path=parsed.path.replace("/src/", "/raw/", 1)).geturl()
    elif parsed.path.startswith(RAW_PREFIX):
        relative_path = parsed.path.removeprefix(RAW_PREFIX)
        download_url = file_url
    else:
        raise ValueError(
            "URL must point to a file inside "
            "V1_V4_1024_electrode_resting_state_data/{src,raw}/master/data/"
        )

    relative_path = unquote(relative_path)
    if not relative_path:
        raise ValueError("URL does not contain a file path after /data/")

    relative_parts = PurePosixPath(relative_path).parts
    if not relative_parts or any(part in {"..", ""} for part in relative_parts):
        raise ValueError("Unsafe file path in URL")

    destination = DATA_ROOT.joinpath(*relative_parts)
    return download_url, destination


def download_file(file_url: str, destination: Path, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Destination already exists: {destination}. "
            "Use --overwrite to replace it."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.parent / f"{destination.name}.part"

    request = Request(file_url, headers={"User-Agent": "avalanches-downloader/1.0"})

    try:
        with urlopen(request) as response:
            content_type = response.headers.get_content_type()
            if content_type == "text/html":
                raise ValueError(
                    "The server returned HTML instead of the file. "
                    "Check that the URL points to a downloadable dataset file."
                )

            with temp_path.open("wb") as target:
                shutil.copyfileobj(response, target)
        temp_path.replace(destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def format_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    args = parse_args()

    try:
        download_url, destination = parse_file_url(args.file_url)
        download_file(download_url, destination, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except HTTPError as error:
        print(f"HTTP error: {error.code} {error.reason}", file=sys.stderr)
        return 1
    except URLError as error:
        print(f"Network error: {error.reason}", file=sys.stderr)
        return 1

    print(f"Downloaded to {format_path(destination)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
