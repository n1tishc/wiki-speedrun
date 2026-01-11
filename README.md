# wiki-speedrun
An AI-assisted Wikipedia “speedrun” (a.k.a. *WikiRacing*) tool that tries to navigate from a **start Wikipedia page** to a **target page** by repeatedly choosing the “best” next link using **semantic embeddings** (Sentence-BERT).

The core idea:  
At each step, the program reads the current article, collects outgoing links, and ranks them by how semantically close they are to the target page.

## Features
- **Greedy navigation**: picks the best next link at each step (fast + simple).
- **Sentence-BERT embeddings** for semantic similarity scoring.
- **BeautifulSoup (BS4)** scraping of Wikipedia HTML (no API required).
- Basic safeguards:
  - avoids revisiting pages (simple loop prevention)
  - rate-limits requests (polite scraping)

## How it Works
1. Fetch the **target page** and extract its intro paragraph.
2. Embed the target intro using SBERT → `E_target`.
3. Start at `start_title`.
4. For each step:
   - Fetch the current page HTML.
   - Collect outgoing article links from the main content.
   - For each candidate link, build a “snippet” using the surrounding paragraph/list text.
   - Embed snippets using SBERT and compute cosine similarity vs `E_target`.
   - Choose the highest-scoring **unvisited** link as the next page.
5. Stop when:
   - you reach the target, or
   - you hit `max_steps`, or
   - the page has no usable candidates.

## Tech Stack
- Python 3.9+
- `sentence-transformers` (SBERT embeddings)
- `beautifulsoup4` + `lxml` (HTML parsing)
- `requests` (HTTP)

## Setup

### 1) Install dependencies
```bash
pip install sentence-transformers beautifulsoup4 lxml requests numpy
