#!/usr/bin/env python3
"""Source check: every arXiv id and DOI in the repository must resolve, and the text
around each mention must name one of the work's authors.

Runs in CI (.github/workflows/sources.yml). Standard library only.

Rules
  NOT_FOUND       the id does not resolve at arXiv, Crossref, DataCite or doi.org.
  NO_AUTHOR       no author surname of the resolved work stands within WINDOW lines of
                  the mention. A bare id cannot be checked by a reader, and a wrong id
                  next to the right author is the typical citation error.
  UNVERIFIABLE    a lookup failed for network reasons after retries. Counts as an error:
                  what could not be checked does not pass.

Exit code 1 if any error remains. The full report goes to stdout and, when
GITHUB_STEP_SUMMARY is set, to the job summary.
"""

import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

WINDOW = 3

TEXT_SUFFIXES = (".md", ".rs", ".py", ".toml", ".yml", ".yaml", ".txt", ".tex", ".bib")

SKIP_PREFIXES = ("data/", "candidates/", "assets/", "tools/check_sources.py")

MAILTO = "noreply@github.com"

USER_AGENT = f"ki-brutmaschine-source-check/1.0 (mailto:{MAILTO})"

ARXIV_NEW = re.compile(
    r"(?:arXiv|arxiv)(?:\.org/(?:abs|pdf|html)/|[:\s]\s*)(\d{4}\.\d{4,5})(?:v\d+)?",
)

ARXIV_OLD = re.compile(r"(?:arXiv|arxiv)(?:\.org/(?:abs|pdf)/|:\s*)([a-z\-]+(?:\.[A-Z]{2})?/\d{7})")

DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>\[\]{}|\\^`]+)")

ATOM = "{http://www.w3.org/2005/Atom}"

# Letters that NFKD does not decompose into a base letter plus accent.
LETTERS = str.maketrans({"ı": "i", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "æ": "ae", "œ": "oe"})


def fold(text):
    """Lowercase ASCII form, so 'Gödel' matches 'Godel' and 'Goedel'."""
    text = text.replace("ö", "oe").replace("ä", "ae").replace("ü", "ue").replace("ß", "ss")
    text = text.replace("Ö", "Oe").replace("Ä", "Ae").replace("Ü", "Ue")
    text = text.translate(LETTERS)
    nfkd = unicodedata.normalize("NFKD", text)

    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def fold_plain(text):
    """Second folding without the German umlaut expansion: 'Gödel' -> 'godel'."""
    text = text.translate(LETTERS)
    nfkd = unicodedata.normalize("NFKD", text)

    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def clean_doi(raw):
    doi = raw.rstrip(".,;:*_")

    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1].rstrip(".,;:*_")

    for suffix in (".pdf", ".html", "/full", "/abstract"):
        if doi.lower().endswith(suffix):
            doi = doi[: -len(suffix)]

    return doi


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], capture_output = True, check = True).stdout

    for path in out.decode("utf-8").split("\0"):
        if path and path.endswith(TEXT_SUFFIXES) and not path.startswith(SKIP_PREFIXES):
            yield path


def collect():
    """Map ('arxiv'|'doi', id) -> list of (path, line number, window text)."""
    mentions = {}

    for path in tracked_files():
        try:
            lines = open(path, encoding = "utf-8").read().splitlines()
        except (UnicodeDecodeError, FileNotFoundError):
            continue

        for i, line in enumerate(lines):
            found = []

            for m in ARXIV_NEW.finditer(line):
                found.append(("arxiv", m.group(1)))

            for m in ARXIV_OLD.finditer(line):
                found.append(("arxiv", m.group(1)))

            for m in DOI.finditer(line):
                doi = clean_doi(m.group(1))

                if doi.lower().startswith("10.48550/arxiv."):
                    found.append(("arxiv", doi.split(".", 2)[2] if doi.count(".") >= 2 else doi))
                else:
                    found.append(("doi", doi.lower()))

            if not found:
                continue

            lo = max(0, i - WINDOW)
            hi = min(len(lines), i + WINDOW + 1)
            window = "\n".join(lines[lo:hi])

            for key in set(found):
                mentions.setdefault(key, []).append((path, i + 1, window))

    return mentions


def fetch(url, accept = None, method = "GET", tries = 4):
    """Return (status, body). status 0 means a network failure after all tries."""
    headers = {"User-Agent": USER_AGENT}

    if accept:
        headers["Accept"] = accept

    for attempt in range(tries):
        req = urllib.request.Request(url, headers = headers, method = method)

        try:
            with urllib.request.urlopen(req, timeout = 30) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            if err.code in (404, 410):
                return err.code, b""

            if err.code in (301, 302, 303, 307, 308):
                return err.code, b""

            if err.code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue

            return err.code, b""
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))

    return 0, b""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def doi_org_exists(doi):
    opener = urllib.request.build_opener(NoRedirect)
    url = "https://doi.org/" + urllib.parse.quote(doi, safe = "/")

    for attempt in range(4):
        req = urllib.request.Request(url, headers = {"User-Agent": USER_AGENT}, method = "HEAD")

        try:
            with opener.open(req, timeout = 30) as resp:
                return resp.status < 400
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                return True

            if err.code == 404:
                return False

            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))

    return None


def resolve_arxiv(ids):
    """Map id -> {'title', 'authors'} or None (not found). Missing key: unverifiable."""
    result = {}
    ids = sorted(ids)

    for start in range(0, len(ids), 40):
        batch = ids[start : start + 40]
        query = urllib.parse.urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
        status, body = fetch("https://export.arxiv.org/api/query?" + query)
        time.sleep(3)

        if status != 200:
            # One bad id makes arXiv reject the whole batch: fall back to single lookups.
            for one in batch:
                q = urllib.parse.urlencode({"id_list": one, "max_results": 1})
                s, b = fetch("https://export.arxiv.org/api/query?" + q)
                time.sleep(3)

                if s == 0:
                    continue

                result[one] = parse_arxiv_entry(b, one) if s == 200 else None

            continue

        root = ET.fromstring(body)

        for entry in root.findall(ATOM + "entry"):
            eid = entry.findtext(ATOM + "id") or ""
            title = (entry.findtext(ATOM + "title") or "").strip()

            if "/abs/" not in eid or title == "Error":
                continue

            short = re.sub(r"v\d+$", "", eid.split("/abs/", 1)[1])
            authors = [a.findtext(ATOM + "name") or "" for a in entry.findall(ATOM + "author")]
            result[short] = {"title": " ".join(title.split()), "authors": authors}

        for one in batch:
            result.setdefault(one, None)

    return result


def parse_arxiv_entry(body, wanted):
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return None

    for entry in root.findall(ATOM + "entry"):
        eid = entry.findtext(ATOM + "id") or ""
        title = (entry.findtext(ATOM + "title") or "").strip()

        if "/abs/" in eid and title != "Error":
            authors = [a.findtext(ATOM + "name") or "" for a in entry.findall(ATOM + "author")]
            return {"title": " ".join(title.split()), "authors": authors}

    return None


def resolve_doi(doi):
    """Return metadata dict, None (not found) or 'unverifiable'."""
    quoted = urllib.parse.quote(doi, safe = "")
    status, body = fetch(f"https://api.crossref.org/works/{quoted}?mailto={MAILTO}")

    if status == 200:
        msg = json.loads(body)["message"]
        authors = [a.get("family") or a.get("name") or "" for a in msg.get("author", [])]
        authors += [e.get("name", "") for e in msg.get("editor", [])]
        title = " ".join((msg.get("title") or [""])[0].split())

        return {"title": title, "authors": authors, "registry": "crossref"}

    status2, body2 = fetch(f"https://api.datacite.org/dois/{quoted}")

    if status2 == 200:
        attrs = json.loads(body2)["data"]["attributes"]
        authors = [c.get("familyName") or c.get("name") or "" for c in attrs.get("creators", [])]
        title = " ".join(((attrs.get("titles") or [{}])[0].get("title") or "").split())

        return {"title": title, "authors": authors, "registry": "datacite"}

    exists = doi_org_exists(doi)

    if exists is True:
        return {"title": "", "authors": [], "registry": "doi.org (no metadata)"}

    if exists is False and status in (404, 410) and status2 in (404, 410):
        return None

    return "unverifiable"


def surnames(authors):
    names = set()

    for a in authors:
        a = a.strip()

        if not a:
            continue

        if "," in a:
            last = a.split(",", 1)[0]
        else:
            last = a.split()[-1]

        last = last.strip(".")

        if len(last) >= 2:
            names.add(last)

    return names


def author_near(meta, window):
    if not meta["authors"]:
        return True

    w1 = fold(window)
    w2 = fold_plain(window)

    for name in surnames(meta["authors"]):
        for n in {fold(name), fold_plain(name)}:
            if re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", w1) or re.search(
                r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", w2
            ):
                return True

    # Consortium papers list hundreds of names; accept a long title fragment instead.
    title = fold_plain(meta.get("title", ""))
    words = re.findall(r"[a-z0-9]+", title)

    if len(words) >= 4:
        frag = " ".join(words[:4])
        flat = " ".join(re.findall(r"[a-z0-9]+", w2))

        if frag in flat:
            return True

    return False


def main():
    mentions = collect()
    arxiv_ids = {i for kind, i in mentions if kind == "arxiv"}
    dois = sorted(i for kind, i in mentions if kind == "doi")

    meta = {}
    arx = resolve_arxiv(arxiv_ids)

    for i in arxiv_ids:
        meta[("arxiv", i)] = arx[i] if i in arx else "unverifiable"

    for d in dois:
        meta[("doi", d)] = resolve_doi(d)
        time.sleep(0.2)

    errors = []

    for key in sorted(mentions):
        kind, ident = key
        m = meta[key]

        for path, line, window in mentions[key]:
            where = f"{path}:{line}"

            if m == "unverifiable":
                errors.append(("UNVERIFIABLE", kind, ident, where, ""))
            elif m is None:
                errors.append(("NOT_FOUND", kind, ident, where, ""))
            elif not author_near(m, window):
                who = ", ".join(m["authors"][:3]) + (" et al." if len(m["authors"]) > 3 else "")
                errors.append(("NO_AUTHOR", kind, ident, where, f"{who} ({m['title']})"))

    report = [f"# Source check", "", f"{len(mentions)} identifiers, {sum(len(v) for v in mentions.values())} mentions, {len(errors)} errors.", ""]

    if errors:
        report += ["| rule | id | where | resolved as |", "|---|---|---|---|"]

        for rule, kind, ident, where, detail in errors:
            report.append(f"| {rule} | {kind}:{ident} | {where} | {detail.replace('|', '/')} |")

    text = "\n".join(report) + "\n"
    sys.stdout.write(text)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")

    if summary:
        with open(summary, "a", encoding = "utf-8") as fh:
            fh.write(text)

    if os.environ.get("SOURCE_CHECK_JSON"):
        with open(os.environ["SOURCE_CHECK_JSON"], "w", encoding = "utf-8") as fh:
            json.dump(
                {
                    "errors": errors,
                    "resolved": {f"{k[0]}:{k[1]}": v for k, v in meta.items()},
                },
                fh,
                ensure_ascii = False,
                indent = 1,
            )

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
