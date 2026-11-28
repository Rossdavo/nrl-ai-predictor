import argparse
import csv
import io
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

YEAR = 2027
URL = f'https://fixturedownload.com/download/csv/nrl-{YEAR}'
JSON_URL = f"https://fixturedownload.com/view/json/nrl-{YEAR}"
OUTPUT = Path(__file__).resolve().parent / 'data' / str(YEAR) / 'nrl_draw.csv'
COLUMNS = ['Match Number', 'Round Number', 'Date', 'Location', 'Home Team', 'Away Team', 'Result']
TEAMS = set('Bears|Broncos|Bulldogs|Cowboys|Dolphins|Dragons|Eels|Knights|Panthers|Rabbitohs|Raiders|Roosters|Sea Eagles|Sharks|Storm|Titans|Warriors|Wests Tigers'.split('|'))


def validate(raw):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames != COLUMNS:
        raise ValueError(f'Unexpected CSV columns: {reader.fieldnames}')
    rows = list(reader)
    if len(rows) != 216:
        raise ValueError(f'Expected 216 fixtures, received {len(rows)}')
    ids, appearances, games, rounds = set(), set(), Counter(), set()
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError('Malformed CSV row')
        match = int(row['Match Number'])
        rnd = int(row['Round Number'])
        kickoff = datetime.strptime(row['Date'], '%d/%m/%Y %H:%M').replace(tzinfo=timezone.utc)
        home, away = row['Home Team'], row['Away Team']
        if match <= 0 or match in ids or not 1 <= rnd <= 27:
            raise ValueError(f'Invalid match number or round: {row}')
        if kickoff.year != YEAR or not row['Location'].strip():
            raise ValueError(f'Invalid date or venue: {row}')
        if home not in TEAMS or away not in TEAMS or home == away:
            raise ValueError(f'Invalid teams: {row}')
        ids.add(match)
        rounds.add(rnd)
        for team in (home, away):
            if (rnd, team) in appearances:
                raise ValueError(f'{team} appears twice in round {rnd}')
            appearances.add((rnd, team))
            games[team] += 1
    if rounds != set(range(1, 28)) or games != Counter({t: 24 for t in TEAMS}):
        raise ValueError(f'Incomplete rounds or team counts: {games}')
    print('Validated: 216 fixtures, 18 teams, 27 rounds, 24 games per team.')


def json_to_csv(data):
    if not isinstance(data, list):
        raise ValueError('Expected a JSON array of fixtures')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS)
    writer.writeheader()
    for item in data:
        kickoff = datetime.fromisoformat(item['DateUtc'].replace('Z', '+00:00'))
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        home_score, away_score = item.get('HomeTeamScore'), item.get('AwayTeamScore')
        result = '' if home_score is None or away_score is None else f'{home_score} - {away_score}'
        writer.writerow(dict(zip(COLUMNS, [item['MatchNumber'], item['RoundNumber'],
            kickoff.astimezone(timezone.utc).strftime('%d/%m/%Y %H:%M'),
            item['Location'], item['HomeTeam'], item['AwayTeam'], result])))
    return buffer.getvalue().encode('utf-8')


def download_draw():
    errors = []
    for url, is_json in [(URL, False), (JSON_URL, True)]:
        try:
            response = requests.get(url, timeout=45, headers={'User-Agent': 'Mozilla/5.0',
                'Accept': 'application/json' if is_json else 'text/csv'})
            print(f'Source: {response.url}; HTTP {response.status_code}; '
                  f'Content-Type: {response.headers.get("Content-Type")}')
            response.raise_for_status()
            if response.content.lstrip().startswith(b'<'):
                raise ValueError('Received HTML instead of fixture data')
            raw = json_to_csv(response.json()) if is_json else response.content
            validate(raw)
            return raw
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f'{url}: {exc}')
            print(f'Source failed: {errors[-1]}')
    raise SystemExit('Both sources failed. Existing draw unchanged. Use --input with a downloaded CSV.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, help='Validate a local source CSV instead of downloading')
    parser.add_argument('--check-only', action='store_true', help='Validate without writing files')
    args = parser.parse_args()
    if args.input:
        raw = args.input.read_bytes()
    else:
        raw = download_draw()
    validate(raw)
    if args.check_only:
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(raw)
        os.replace(temp, OUTPUT)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
