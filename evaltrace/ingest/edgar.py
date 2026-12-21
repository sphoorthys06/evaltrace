"""Download 10-K filings from SEC EDGAR and turn them into clean text.

SEC asks every client to send a User-Agent with a contact email and to stay under
10 requests per second: set SEC_USER_AGENT="Your Name you@example.com".
Run on your own machine:  evaltrace ingest --tickers AAPL MSFT JPM --years 2024 2025
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


@dataclass
class Filing:
    ticker: str
    cik: int
    year: int          # fiscal year the report covers (from reportDate)
    accession: str
    primary_doc: str
    filed: str

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}-{self.year}-10K"


class Edgar:
    def __init__(self, user_agent: str | None = None, cache_dir: str | Path = "data/raw", min_interval_s: float = 0.15):
        self.ua = user_agent or os.getenv("SEC_USER_AGENT")
        if not self.ua or "@" not in self.ua:
            raise SystemExit('Set SEC_USER_AGENT="Your Name you@example.com" (SEC requires a contact).')
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.min_interval, self._last = min_interval_s, 0.0

    def _get(self, url: str) -> bytes:
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self._last = time.time()
            return r.read()

    def cik_map(self) -> dict[str, int]:
        path = self.cache / "company_tickers.json"
        if not path.exists():
            path.write_bytes(self._get(TICKERS_URL))
        data = json.loads(path.read_text())
        return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}

    def _filing_pages(self, cik: int, min_year: int | None):
        """EDGAR's main submissions file holds only the latest ~1,000 filings. Companies that
        file a lot (banks issue thousands of structured-note prospectuses) push their 10-Ks
        into older pages, listed under filings.files. Walk those too, newest first."""
        subs = json.loads(self._get(SUBMISSIONS_URL.format(cik=cik)))
        yield subs["filings"]["recent"]
        for page in subs["filings"].get("files", []):
            if min_year and page.get("filingTo", "9999")[:4] < str(min_year):
                break
            yield json.loads(self._get(PAGE_URL.format(name=page["name"])))

    @staticmethod
    def _fiscal_year(report_date: str, filed: str) -> int:
        if report_date:
            return int(report_date[:4])
        # no reportDate: a 10-K filed in Jan-Jun covers the previous calendar year
        return int(filed[:4]) - (1 if int(filed[5:7]) <= 6 else 0)

    def ten_ks(self, ticker: str, years: list[int] | None = None) -> list[Filing]:
        cik = self.cik_map()[ticker.upper()]
        found: dict[int, Filing] = {}
        for r in self._filing_pages(cik, min(years) if years else None):
            for form, acc, doc, rep, filed in zip(r["form"], r["accessionNumber"], r["primaryDocument"],
                                                  r.get("reportDate", [""] * len(r["form"])), r["filingDate"]):
                if form != "10-K":
                    continue
                year = self._fiscal_year(rep, filed)
                if years and year not in years:
                    continue
                if year not in found or filed > found[year].filed:  # keep the latest original 10-K per year
                    found[year] = Filing(ticker.upper(), cik, year, acc, doc, filed)
            if years and all(y in found for y in years):
                break
        return sorted(found.values(), key=lambda f: -f.year)

    def download(self, f: Filing) -> Path:
        path = self.cache / f"{f.doc_id}.html"
        if not path.exists():
            url = ARCHIVE_URL.format(cik=f.cik, acc=f.accession.replace("-", ""), doc=f.primary_doc)
            path.write_bytes(self._get(url))
        return path


def html_to_text(html: str) -> str:
    """Readable text from 10-K HTML (inline XBRL included). Keeps table rows as lines."""
    import warnings

    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # inline-XBRL 10-Ks are XHTML
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in ("$", ")", "%")]
        tr.replace_with(soup.new_string("\n" + " | ".join(cells) + "\n"))
    for br in soup.find_all(["br", "p", "div", "li", "h1", "h2", "h3", "h4"]):
        br.insert_after(soup.new_string("\n"))
    text = soup.get_text()
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()
