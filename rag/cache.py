import json
from pathlib import Path


# ==================================================
# CACHE CONFIG
# ==================================================
CACHE_DIR = Path("cache")

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ==================================================
# GET CACHE FILE
# ==================================================
def get_cache_path(collection_name):

    return CACHE_DIR / f"{collection_name}.json"


# ==================================================
# LOAD DOCUMENT CACHE
# ==================================================
def load_cache(collection_name):

    cache_path = get_cache_path(
        collection_name
    )

    if not cache_path.exists():

        return {
            "overview": None,
            "summary": None,
        }

    try:

        with open(
            cache_path,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    except (
        json.JSONDecodeError,
        OSError,
    ):

        return {
            "overview": None,
            "summary": None,
        }


# ==================================================
# SAVE DOCUMENT CACHE
# ==================================================
def save_cache(
    collection_name,
    cache_data,
):

    cache_path = get_cache_path(
        collection_name
    )

    with open(
        cache_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            cache_data,
            file,
            ensure_ascii=False,
            indent=4,
        )