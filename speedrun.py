# pip install sentence-transformers beautifulsoup4 lxml requests numpy

import re
import time
from urllib.parse import unquote, quote

import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import numpy as np

WIKI_BASE = "https://en.wikipedia.org"
HEADERS = {"User-Agent": "WikiRaceAI/0.1 (contact: you@example.com) Python requests"}

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
session = requests.Session()

def _clean_text(s: str) -> str:
    s = re.sub(r"\[\d+\]", "", s)   # remove [12]
    s = re.sub(r"\s+", " ", s).strip()
    return s

def title_to_url(title: str) -> str:
    return f"{WIKI_BASE}/wiki/{quote(title.replace(' ', '_'))}"

def href_to_title(href: str) -> str:
    t = href.split("/wiki/", 1)[-1]
    return unquote(t).replace("_", " ")

def fetch_soup(title: str) -> BeautifulSoup:
    url = title_to_url(title)
    r = session.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    time.sleep(0.2)  # be polite
    return BeautifulSoup(r.text, "lxml")

def extract_intro(soup: BeautifulSoup, min_len: int = 120) -> str:
    body = soup.select_one("div.mw-parser-output")
    if not body:
        return ""
    for p in body.find_all("p", recursive=False):
        txt = _clean_text(p.get_text(" ", strip=True))
        if len(txt) >= min_len:
            return txt
    for p in body.find_all("p"):
        txt = _clean_text(p.get_text(" ", strip=True))
        if len(txt) >= min_len:
            return txt
    return ""

def extract_candidates_with_context(soup: BeautifulSoup, max_links: int = 200):
    body = soup.select_one("div.mw-parser-output")
    if not body:
        return []

    seen = set()
    out = []

    for node in body.find_all(["p", "ul", "ol"]):
        ctx = _clean_text(node.get_text(" ", strip=True))
        if len(ctx) < 40:
            continue

        for a in node.find_all("a", href=True):
            href = a["href"]

            if not href.startswith("/wiki/"):
                continue
            if "#" in href:
                continue
            if any(href.startswith(p) for p in (
                "/wiki/Special:", "/wiki/Help:", "/wiki/File:", "/wiki/Category:",
                "/wiki/Talk:", "/wiki/Portal:", "/wiki/Wikipedia:"
            )):
                continue
            if ":" in href.split("/wiki/", 1)[-1]:
                continue

            title = href_to_title(href)
            if title in seen:
                continue
            seen.add(title)

            snippet = ctx if len(ctx) <= 280 else (ctx[:277] + "...")
            out.append({"title": title, "text": snippet})

            if len(out) >= max_links:
                return out

    return out

def greedy_wikirace(start_title: str, target_title: str, max_steps: int):
    # Embed target once (use target intro)
    target_soup = fetch_soup(target_title)
    target_intro = extract_intro(target_soup) or target_title
    E_target = model.encode(target_intro, normalize_embeddings=True)

    path = [start_title]
    visited = {start_title}
    cur = start_title

    for _ in range(max_steps):
        if cur == target_title:
            return path

        soup = fetch_soup(cur)
        cands = extract_candidates_with_context(soup, max_links=250)
        if not cands:
            return path  # stuck

        # Rank candidates by similarity using local context text (no extra page fetches)
        texts = [c["text"] or c["title"] for c in cands]
        E = model.encode(texts, normalize_embeddings=True)
        scores = E @ E_target

        # pick best unvisited
        order = np.argsort(-scores)
        nxt = None
        for i in order:
            t = cands[i]["title"]
            if t not in visited:
                nxt = t
                break

        if nxt is None:
            return path  # looped / exhausted

        visited.add(nxt)
        path.append(nxt)
        cur = nxt

    return path

# Example:
print(" -> ".join(greedy_wikirace("Cat", "Dog", 15)))
