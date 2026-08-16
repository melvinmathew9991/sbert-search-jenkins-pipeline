"""Streamlit front end - a client of the FastAPI service.

This app holds no index and no model. It calls the API, which means the UI can
be restarted, scaled or replaced without touching serving, and a failure is
attributable: if the API's ``/ready`` is green and the page is not, the fault is
here.

An earlier version loaded the index into the Streamlit process. That made the
search path impossible to test without driving a browser, and gave every UI
replica its own copy of the index in memory.
"""

from __future__ import annotations

from pathlib import Path

import requests
import streamlit as st

from sbert_search.config import get_settings

ASSETS = Path(__file__).resolve().parent
APP_TITLE = "Semantic Project Search"
TIMEOUT_SECONDS = 15


def _inject_css() -> None:
    stylesheet = ASSETS / "style.css"
    if stylesheet.exists():
        st.markdown(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>", True)


def _api_base() -> str:
    return get_settings().api_url.rstrip("/")


def _get(path: str, **params):
    """One place for every call, so failures render the same way everywhere."""
    return requests.get(f"{_api_base()}{path}", params=params or None, timeout=TIMEOUT_SECONDS)


def main() -> None:
    settings = get_settings()
    st.set_page_config(page_title=APP_TITLE, page_icon="🔍", layout="centered")
    st.title(APP_TITLE)
    _inject_css()

    try:
        readiness = _get("/ready")
    except requests.RequestException as exc:
        st.error(f"Cannot reach the search API at {_api_base()}.")
        st.caption("Start it with `make api`, or `docker compose up` to run the whole stack.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    if readiness.status_code != 200:
        detail = readiness.json().get("detail", "the API is not ready")
        st.error("The search API is running but cannot serve queries.")
        st.code(str(detail))
        st.caption("Usually this means the index has not been built yet: `sbert-search build`.")
        st.stop()

    info = _get("/index-info").json()
    query = st.text_input("Search projects", placeholder="e.g. credit card fraud detection")
    top_k = st.slider("Results", 1, 10, settings.num_search_results)

    if not query.strip():
        st.info(f"Enter a query to search {info.get('projects', 0)} projects.")
        return

    response = _get("/search", q=query, top_k=top_k)
    if response.status_code != 200:
        st.error("The search request failed.")
        st.code(response.text)
        return

    payload = response.json()
    if payload["count"] == 0:
        st.warning("No relevant results found for your query. Try different wording.")
        return

    for result in payload["results"]:
        st.markdown(f"**{result['rank']}. {result['title']}**")
        st.caption(f"relevance {result['score']:.3f}")

    with st.expander("Index details"):
        st.write(info)


main()
