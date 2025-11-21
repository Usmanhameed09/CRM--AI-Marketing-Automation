import json, os, uuid

FILE = "ads.json"

def save_ad(ad: dict) -> dict:
    """Insert or update ad in JSON store. Returns saved ad with uid."""
    ads = []
    if os.path.exists(FILE):
        try:
            with open(FILE, "r") as f:
                ads = json.load(f)
        except json.JSONDecodeError:
            ads = []

    # Assign new uid if not already present
    if "uid" not in ad or not ad["uid"]:
        ad["uid"] = str(uuid.uuid4())

    # Update if uid exists
    ads = [a for a in ads if a.get("uid") != ad["uid"]]
    ads.append(ad)

    with open(FILE, "w") as f:
        json.dump(ads, f, indent=2)

    return ad

def get_last_ad() -> dict | None:
    """Return the last ad saved (or None)."""
    if not os.path.exists(FILE):
        return None
    try:
        with open(FILE, "r") as f:
            ads = json.load(f)
            return ads[-1] if ads else None
    except json.JSONDecodeError:
        return None

def get_ad(uid: str) -> dict | None:
    """Fetch ad by uid."""
    if not os.path.exists(FILE):
        return None
    try:
        with open(FILE, "r") as f:
            ads = json.load(f)
            for ad in ads:
                if ad.get("uid") == uid:
                    return ad
    except json.JSONDecodeError:
        return None
    return None
