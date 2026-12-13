"""
STEP 2: Past floods, the "right answers" our AI learns from.

Source: the India Flood Inventory (IFI) from IIT Delhi's HydroSense Lab,
made with the India Meteorological Department (IMD). It lists thousands of
real flood events since 1967: when they started and ended, and which
districts were hit.
Paper: Saharia et al. (2021), Natural Hazards 108, 619-633.

What this script does:
  1. Downloads the inventory (a CSV file, no sign-up needed).
  2. Splits each event into one row per district.
  3. Matches the district names to our map from step 1. Spellings differ a
     lot ("Ananthapuramu" / "Anantapur", "Gurgaon" / "Gurugram"), so we use
     fuzzy matching.
  4. Saves a table: district_id, flood start date, flood end date.

Run:  python src/02_flood_history.py
"""

import re
from difflib import SequenceMatcher

import pandas as pd
import requests

import config

IFI_URL = ("https://raw.githubusercontent.com/hydrosenselab/India-Flood-Inventory/"
           "HEAD/v3.0/India_Flood_Inventory_v3.csv")
FIRST_YEAR = 2000  # the inventory has district names from about 2000

# Different spellings of state names in the inventory, mapped to ours
STATE_ALIASES = {
    "jammu and kashmir": "Jammu & Kashmir", "new delhi": "Delhi",
    "orissa": "Odisha", "uttaranchal": "Uttarakhand", "pondicherry": "Puducherry",
    "daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadar&nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
}
# Districts known by more than one name (renamed, or spelled differently).
# Each line is one district; any name on the line counts as the same district.
SAME_DISTRICT = [
    "gurgaon gurugram", "mewat nuh", "allahabad prayagraj", "faizabad ayodhya",
    "kadapa ysr ysrkadapa kadapaysr cuddapah", "nellore spsrnellore sripottisriramulunellore",
    "anantapur ananthapuramu anantapuramu ananthapuramuamu", "hoshangabad narmadapuram",
    "bangalore bengaluru bengaluruurban bangaloreurban", "bangalorerural bengalururural",
    "mysore mysuru", "belgaum belagavi", "gulbarga kalaburagi", "bellary ballari",
    "bijapur vijayapura", "shimoga shivamogga", "tumkur tumakuru",
    "chikmagalur chikkamagaluru", "bidar beedar", "bid beed", "osmanabad dharashiv",
    "aurangabad chhatrapatisambhajinagar", "ahmadnagar ahmednagar ahilyanagar",
    "thedangs dangs", "batod botad", "kamrupmetropolitan kamrupmetro",
    # Sikkim ("East District" becomes "east" once the word "district" is removed)
    "east gangtok eastsikkim", "north mangan northsikkim",
    "south namchi southsikkim", "west gyalshing geyzing westsikkim",
    # West Bengal ("24" disappears because we keep only letters)
    "northtwentyfourparganas northparganas", "southtwentyfourparganas southparganas",
    "kochbihar coochbehar", "haora howrah", "hugli hooghly", "darjiling darjeeling",
    "maldah malda", "puruliya purulia", "barddhaman bardhaman burdwan purbabardhaman",
    # Jammu & Kashmir, Arunachal, Assam, Punjab, Telangana
    "punch poonch", "baramula baramulla", "badgam budgam", "shupiyan shopian",
    "papumpare itanagar capitalcomplex", "karbianglongwest westkarbianglong",
    "karbianglongeast eastkarbianglong karbianglong",
    "muktsar srimuktsarsahib srisrimuktsarsahibsahib", "rupnagar ropar",
    "sahibzadaajitsinghnagar mohali sasnagar", "shahidbhagatsinghnagar nawanshahr",
    "firozpur ferozepur", "bhadradri bhadradrikothagudem", "hydrabad hyderabad",
    "jayashankar jayashankarbhupalpally", "jogulamba jogulambagadwal",
    "komarambheem komarambheemasifabad", "yadadribhongiri yadadribhuvanagiri",
    "kozhikode calicut", "thiruvananthapuram trivandrum", "alappuzha alleppey",
    "kollam quilon", "vadodara baroda", "jyotibaphulenagar amroha",
    "kanshiramnagar kasganj", "mahamayanagar hathras", "samli shamli",
    "santravidasnagarbhadohi santravidasnagar bhadohi", "raigarh raigad",
    "dohad dahod", "mahesana mehsana", "kachchh kutch", "kheri lakhimpurkheri",
]
CANONICAL = {name: line.split()[0] for line in SAME_DISTRICT for name in line.split()}


def simplify(name: str) -> str:
    """Lowercase and keep only letters, so 'Y.S.R.' and 'YSR' look the same."""
    name = re.sub(r"\(.*?\)", "", str(name).lower())
    name = re.sub(r"\bdistrict\b|\bdist\b", "", name)
    name = re.sub(r"[^a-z]", "", name)
    return CANONICAL.get(name, name)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def main():
    raw_file = config.RAW / "india_flood_inventory_v3.csv"
    if not raw_file.exists():
        print("Downloading the India Flood Inventory ...")
        raw_file.write_bytes(requests.get(IFI_URL, timeout=120).content)
    ifi = pd.read_csv(raw_file, encoding_errors="replace")

    ifi["start"] = pd.to_datetime(ifi["Start Date"], dayfirst=True, errors="coerce")
    ifi["end"] = pd.to_datetime(ifi["End Date"], dayfirst=True, errors="coerce")
    ifi["end"] = ifi["end"].fillna(ifi["start"])
    ifi = ifi[(ifi["start"].dt.year >= FIRST_YEAR) & ifi["Districts"].notna()]
    # Keep floods and heavy-rain events; drop events that were only landslides
    cause = ifi["Main Cause"].fillna("").str.lower()
    ifi = ifi[~(cause.str.contains("landslide") & ~cause.str.contains("flood|rain"))]
    print(f"{len(ifi):,} flood events since {FIRST_YEAR} with district names")

    districts = pd.read_csv(config.PROCESSED / "districts.csv")
    districts["key"] = districts["district"].map(simplify)

    rows, unmatched = [], []
    for _, event in ifi.iterrows():
        states = [s.strip() for s in str(event["State"]).split(",")]
        states = [STATE_ALIASES.get(s.lower(), s) for s in states]
        candidates = districts[districts["state"].isin(states)]
        if candidates.empty:
            candidates = districts

        for name in str(event["Districts"]).split(","):
            key = simplify(name)
            if not key:
                continue
            scores = candidates["key"].map(lambda k: similarity(key, k))
            best = scores.idxmax()
            if scores[best] < 0.8:  # try the whole country (state may be wrong)
                all_scores = districts["key"].map(lambda k: similarity(key, k))
                if all_scores.max() > scores[best]:
                    scores, best = all_scores, all_scores.idxmax()
            if scores[best] >= 0.8:
                rows.append({"district_id": districts.at[best, "district_id"],
                             "start": event["start"].date(), "end": event["end"].date(),
                             "cause": event["Main Cause"], "event_id": event["UEI"]})
            else:
                unmatched.append(f"{name.strip()} ({event['State']})")

    floods = pd.DataFrame(rows).drop_duplicates(["district_id", "start", "end"])
    floods.to_csv(config.PROCESSED / "flood_events.csv", index=False)

    total = len(rows) + len(unmatched)
    print(f"Matched {len(rows):,} of {total:,} district mentions "
          f"({100 * len(rows) / total:.0f}%)")
    if unmatched:
        common = pd.Series(unmatched).value_counts().head(15)
        print(f"Most common names we couldn't match:\n{common.to_string()}")

    print(f"\nSaved {len(floods):,} district-flood records to data/processed/flood_events.csv")
    floods["year"] = pd.to_datetime(floods["start"]).dt.year
    print("\nDistrict-floods per year:")
    print(floods["year"].value_counts().sort_index().to_string())

    top = (floods.merge(districts, on="district_id")
           .groupby(["district", "state"]).size().nlargest(15))
    print("\nDistricts with the most recorded floods since 2000:")
    print(top.to_string())


if __name__ == "__main__":
    main()
