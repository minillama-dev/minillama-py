"""Optional DuckDuckGo web search helper for MiniLlama chat.

Only invoked when the user explicitly triggers /minillama/web-search.
Uses only stdlib and requests; no extra dependencies.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import requests

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
SEARCH_TIMEOUT = 8.0
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _unwrap_ddg_url(href: str) -> str:
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "").lower() and parsed.path.startswith("/l/"):
        uddg = (parse_qs(parsed.query).get("uddg") or [""])[0]
        if uddg:
            return unquote(uddg)
    return href


class _DDGParser(HTMLParser):
    """Parse DuckDuckGo HTML or Lite search result pages into title/url/snippet dicts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None
        self._buf: list[str] = []
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls_tokens = set((attr_map.get("class") or "").split())

        if self._capture is not None:
            self._depth += 1
            return

        if tag == "a" and ("result__a" in cls_tokens or "result-link" in cls_tokens):
            url = _unwrap_ddg_url(attr_map.get("href") or "")
            if url.startswith(("http://", "https://")):
                if self._current is not None and self._current.get("title") and self._current.get("url"):
                    self.results.append(self._current)
                self._current = {"title": "", "url": url, "snippet": ""}
                self._capture = "title"
                self._buf = []
                self._depth = 1
        elif ("result__snippet" in cls_tokens or "result-snippet" in cls_tokens) and self._current is not None:
            self._capture = "snippet"
            self._buf = []
            self._depth = 1

    def handle_endtag(self, tag: str) -> None:
        if self._capture is None:
            return
        self._depth -= 1
        if self._depth > 0:
            return
        text = _clean_text("".join(self._buf))
        if self._capture == "title" and self._current is not None:
            self._current["title"] = text
            if not text:
                self._current = None
        elif self._capture == "snippet" and self._current is not None:
            self._current["snippet"] = text
            self.results.append(self._current)
            self._current = None
        self._capture = None
        self._buf = []

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._buf.append(data)

    def flush_pending(self) -> list[dict[str, str]]:
        if self._current is not None and self._current.get("title") and self._current.get("url"):
            self.results.append(self._current)
            self._current = None
        return self.results


def parse_duckduckgo_html(html_text: str, max_results: int = 5) -> list[dict[str, str]]:
    """Extract up to *max_results* ``{title, url, snippet}`` items from DDG HTML/Lite."""
    parser = _DDGParser()
    parser.feed(html_text or "")
    parser.close()
    items = parser.flush_pending()
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for item in items:
        url = item.get("url") or ""
        title = item.get("title") or ""
        if not url or not title or url in seen:
            continue
        seen.add(url)
        out.append({
            "title": title,
            "url": url,
            "snippet": item.get("snippet") or "",
        })
        if len(out) >= max_results:
            break
    return out


def search(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Run an explicit DuckDuckGo web search and return ``[{title, url, snippet}]``."""
    q = _clean_text(str(query or ""))
    if not q:
        raise ValueError("query is required")
    limit = max(1, min(int(max_results or 5), 15))

    last_exc: Exception | None = None
    for endpoint in (DDG_HTML_URL, DDG_LITE_URL):
        try:
            resp = requests.post(
                endpoint,
                data={"q": q},
                headers=_HEADERS,
                timeout=SEARCH_TIMEOUT,
            )
            resp.raise_for_status()
            results = parse_duckduckgo_html(resp.text, max_results=limit)
            if results:
                return results
        except requests.RequestException as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise RuntimeError(f"web search failed: {last_exc}") from last_exc
    return []
