import argparse
import csv
import io
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

YEAR = 2027

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "nrl-2027-UTC.csv"
OUTPUT = BASE_DIR / "data" / str(YEAR) / "nrl_draw.csv"

COLUMNS = [
    "Match Number",
    "Round Number",
    "Date",
    "Location",
    "Home Team",
    "Away Team",
    "Result",
]

TEAMS = set(
    "Bears|Broncos|Bulldogs|Cowboys|Dolphins|Dragons|"
    "Eels|Knights|Panthers|Rabbitohs|Raiders|Roosters|"
    "Sea Eagles|Sharks|Storm|Titans|Warriors|Wests Tigers"
    .split("|")
)


def validate(raw):
    reader = csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"))
    )

    if reader.fieldnames != COLUMNS:
        raise ValueError(
            f"Unexpected CSV columns: {reader.fieldnames}"
        )

    rows = list(reader)

    if len(rows) != 216:
        raise ValueError(
            f"Expected 216 fixtures, received {len(rows)}"
        )

    ids = set()
    appearances = set()
    games = Counter()
    rounds = set()

    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("Malformed CSV row")

        match = int(row["Match Number"])
        rnd = int(row["Round Number"])

        kickoff = datetime.strptime(
            row["Date"], "%d/%m/%Y %H:%M"
        ).replace(tzinfo=timezone.utc)

        home = row["Home Team"]
        away = row["Away Team"]

        if match <= 0 or match in ids or not 1 <= rnd <= 27:
            raise ValueError(
                f"Invalid match number or round: {row}"
            )

        if kickoff.year != YEAR or not row["Location"].strip():
            raise ValueError(f"Invalid date or venue: {row}")

        if home not in TEAMS or away not in TEAMS or home == away:
            raise ValueError(f"Invalid teams: {row}")

        ids.add(match)
        rounds.add(rnd)

        for team in (home, away):
            if (rnd, team) in appearances:
                raise ValueError(
                    f"{team} appears twice in round {rnd}"
                )

            appearances.add((rnd, team))
            games[team] += 1

    if rounds != set(range(1, 28)):
        raise ValueError("Incomplete rounds")

    if games != Counter({team: 24 for team in TEAMS}):
        raise ValueError(f"Incorrect team match counts: {games}")

    print("[PASS] 216 fixtures")
    print("[PASS] 18 teams")
    print("[PASS] 27 rounds")
    print("[PASS] 24 games per team")
    print("[PASS] 3 byes per team")
    print("[PASS] No duplicate match numbers")
    print("[PASS] No duplicate team appearances per round")
    print("[PASS] All dates and venues validated")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT,
        help="Source CSV file",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate without writing files",
    )

    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(
            f"Source CSV not found: {args.input}"
        )

    print(f"[INFO] Reading {args.input}")

    raw = args.input.read_bytes()

    validate(raw)

    if args.check_only:
        print("[INFO] Validation only. No files changed.")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    temp = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=OUTPUT.parent,
            delete=False,
        ) as handle:
            temp = Path(handle.name)
            handle.write(raw)

        os.replace(temp, OUTPUT)

    finally:
        if temp is not None and temp.exists():
            temp.unlink()

    print(f"[SUCCESS] Saved {OUTPUT}")
    print("[SUCCESS] 2027 NRL draw imported successfully")


if __name__ == "__main__":
    main()
