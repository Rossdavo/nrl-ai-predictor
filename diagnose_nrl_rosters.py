
#!/usr/bin/env python3
"""
diagnose_nrl_rosters.py

Read-only diagnostic for the official NRL signings
and contract tracker.

It DOES NOT:
- modify existing roster files
- modify player_master.csv
- alter predictions
- alter ratings
- write any data files

It downloads the official tracker once and examines
the HTML structure for 2027 contracted player data.
"""

from __future__ import annotations

import time
from html.parser import HTMLParser

import requests


URL = (
    "https://www.nrl.com/news/2026/01/01/"
    "2026-nrl-signings-tracker-the-latest-from-all-17-clubs/"
)

CONNECT_TIMEOUT = 5
READ_TIMEOUT = 30

NEEDLES = [
    "2027",
    "2028",
    "Perth Bears",
    "Brisbane Broncos",
    "Canterbury Bulldogs",
    "Penrith Panthers",
    "Toby Sexton",
    "Nick Meaney",
    "Josh Curran",
    "Contracted",
    "Development",
    "Train and trial",
    "Departures",
    "Signings",
]

TAG_PATTERNS = [
    "<table",
    "<tr",
    "<td",
    "<th",
    "<h2",
    "<h3",
    "<h4",
    "<iframe",
    "<script",
    "<li",
    "<div",
]


def log(message: str) -> None:
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True,
    )


def show_context(
    text: str,
    needle: str,
    radius: int = 1000,
) -> None:

    idx = text.lower().find(needle.lower())

    print(
        f"\n===== CONTEXT: {needle} =====",
        flush=True,
    )

    if idx < 0:
        print("NOT FOUND", flush=True)
        return

    start = max(0, idx - radius)
    end = min(
        len(text),
        idx + len(needle) + radius,
    )

    snippet = text[start:end]
    print(snippet.replace("\r", "\\r"), flush=True)


class RosterHTMLParser(HTMLParser):

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.headings = []
        self.tables = []
        self.iframes = []

        self.current_heading = ""
        self.heading_tag = None
        self.heading_parts = []

        self.table = None
        self.row = None
        self.cell = None

    def finish_cell(self):

        if self.cell is not None:

            value = " ".join(
                " ".join(self.cell).split()
            )

            if self.row is not None:
                self.row.append(value)

            self.cell = None

    def finish_row(self):

        self.finish_cell()

        if self.row is not None:

            if self.table is not None and self.row:
                self.table["rows"].append(self.row)

            self.row = None

    def finish_table(self):

        self.finish_row()

        if self.table is not None:
            self.tables.append(self.table)
            self.table = None

    def handle_starttag(self, tag, attrs):

        tag = tag.lower()
        attributes = dict(attrs)

        if tag in {"h2", "h3", "h4"}:

            self.heading_tag = tag
            self.heading_parts = []

        elif tag == "table":

            self.finish_table()

            self.table = {
                "heading": self.current_heading,
                "rows": [],
            }

        elif tag == "tr" and self.table is not None:

            self.finish_row()
            self.row = []

        elif tag in {"td", "th"}:

            if self.table is not None:

                self.finish_cell()

                if self.row is None:
                    self.row = []

                self.cell = []

        elif tag == "iframe":

            self.iframes.append(
                attributes.get("src", "")
            )

    def handle_data(self, data):

        if self.heading_tag is not None:
            self.heading_parts.append(data)

        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):

        tag = tag.lower()

        if tag == self.heading_tag:

            heading = " ".join(
                " ".join(self.heading_parts).split()
            )

            if heading:
                self.headings.append(heading)
                self.current_heading = heading

            self.heading_tag = None
            self.heading_parts = []

        elif tag in {"td", "th"}:

            self.finish_cell()

        elif tag == "tr":

            self.finish_row()

        elif tag == "table":

            self.finish_table()

    def close(self):

        super().close()
        self.finish_table()


def main() -> int:

    try:

        log("NRL ROSTER RAW RESPONSE DIAGNOSTIC")
        log(f"Fetching: {URL}")

        response = requests.get(
            URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 "
                    "NRL-AI-Predictor diagnostic"
                ),
                "Accept": (
                    "text/html,application/xhtml+xml"
                ),
                "Connection": "close",
            },
            timeout=(
                CONNECT_TIMEOUT,
                READ_TIMEOUT,
            ),
        )

        log(f"HTTP status: {response.status_code}")
        log(f"Response URL: {response.url}")

        log(
            "Content-Type: "
            f"{response.headers.get('content-type', '')}"
        )

        log(f"Bytes: {len(response.content):,}")

        response.raise_for_status()

        text = response.text
        lower = text.lower()

        log(f"Characters: {len(text):,}")

        print(
            "\n===== NEEDLE CHECKS =====",
            flush=True,
        )

        for needle in NEEDLES:

            idx = lower.find(needle.lower())

            result = (
                f"FOUND at {idx}"
                if idx >= 0
                else "NOT FOUND"
            )

            print(
                f"{needle!r}: {result}",
                flush=True,
            )

        print(
            "\n===== RAW TAG COUNTS =====",
            flush=True,
        )

        for tag in TAG_PATTERNS:

            print(
                f"{tag}: {lower.count(tag)}",
                flush=True,
            )

        print(
            "\n===== PARSING HTML =====",
            flush=True,
        )

        parser = RosterHTMLParser()
        parser.feed(text)
        parser.close()

        print(
            "\n===== HEADINGS =====",
            flush=True,
        )

        for index, heading in enumerate(
            parser.headings,
            start=1,
        ):

            print(
                f"{index}. {heading}",
                flush=True,
            )

        print(
            "\n===== TABLE SUMMARY =====",
            flush=True,
        )

        print(
            f"Tables found: {len(parser.tables)}",
            flush=True,
        )

        for index, table in enumerate(
            parser.tables,
            start=1,
        ):

            print(
                f"\n===== TABLE {index} =====",
                flush=True,
            )

            print(
                f"Heading: {table['heading']}",
                flush=True,
            )

            print(
                f"Rows: {len(table['rows'])}",
                flush=True,
            )

            for row in table["rows"][:6]:
                print(row, flush=True)

        print(
            "\n===== EMBEDDED IFRAMES =====",
            flush=True,
        )

        print(
            f"Iframes found: {len(parser.iframes)}",
            flush=True,
        )

        for iframe in parser.iframes:
            print(iframe, flush=True)

        print(
            "\n===== PERTH BEARS TABLE CHECK =====",
            flush=True,
        )

        perth_tables = 0

        for table in parser.tables:

            heading = table["heading"].lower()

            if "perth" in heading or "bears" in heading:

                perth_tables += 1

                print(
                    f"\nHeading: {table['heading']}",
                    flush=True,
                )

                for row in table["rows"]:
                    print(row, flush=True)

        print(
            f"Perth tables found: {perth_tables}",
            flush=True,
        )

        for needle in [
            "Perth Bears",
            "Toby Sexton",
            "Nick Meaney",
            "2027",
        ]:

            show_context(text, needle)

        print(
            "\n===== FIRST 1500 RAW CHARACTERS =====",
            flush=True,
        )

        print(
            text[:1500].replace("\r", "\\r"),
            flush=True,
        )

        print(
            "\n===== DIAGNOSTIC SUMMARY =====",
            flush=True,
        )

        print(
            f"HTTP status: {response.status_code}",
            flush=True,
        )

        print(
            f"Tables: {len(parser.tables)}",
            flush=True,
        )

        print(
            f"Headings: {len(parser.headings)}",
            flush=True,
        )

        print(
            f"Iframes: {len(parser.iframes)}",
            flush=True,
        )

        print(
            f"Perth tables: {perth_tables}",
            flush=True,
        )

        print(
            "2027 mentioned: "
            f"{'YES' if '2027' in text else 'NO'}",
            flush=True,
        )

        log("DIAGNOSTIC COMPLETE")
        log("No existing data files modified.")

        return 0

    except Exception as exc:

        log(
            f"FAILED: {type(exc).__name__}: {exc}"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
