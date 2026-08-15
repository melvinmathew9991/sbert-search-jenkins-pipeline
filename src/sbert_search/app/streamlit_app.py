"""Streamlit front end.

Differences from the original ``app.py``:

* The index and mappings are loaded once via ``@st.cache_resource`` instead of
  on every rerun (Streamlit re-executes the whole script on each interaction,
  so the original re-read the FAISS index on every keystroke).
* A failed load renders an actionable error instead of a raw traceback.
* Results show their relevance score and rank, and an empty result set is
  distinguished from an error - the original reported both as
  "No relevant results found", so a broken index looked like a bad query.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sbert_search.config import get_settings
from sbert_search.index.vector_index import IndexIntegrityError
from sbert_search.pipeline.search import SearchService, load_search_service

ASSETS = Path(__file__).resolve().parent
APP_TITLE = "ProjectPro Search Bar"


@st.cache_resource(show_spinner="Loading search index...")
def _get_service() -> SearchService:
    return load_search_service(get_settings())


def _inject_css() -> None:
    stylesheet = ASSETS / "style.css"
    if stylesheet.exists():
        st.markdown(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>", True)


def main() -> None:
    settings = get_settings()
    st.set_page_config(page_title=APP_TITLE, page_icon="🔍", layout="centered")

    logo = ASSETS / "projectpro_logo_black.png"
    if logo.exists():
        st.image(str(logo), width=350)
    st.title(APP_TITLE)
    _inject_css()

    try:
        service = _get_service()
    except IndexIntegrityError as exc:
        st.error(
            "The search index and its project mappings do not match, so results "
            "would be wrong. The service is not serving until it is rebuilt."
        )
        st.code(str(exc))
        st.stop()
    except Exception as exc:  # surfaced to the operator instead of a traceback
        st.error("The search index could not be loaded.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    query = st.text_input("Search projects", placeholder="e.g. credit card fraud detection")
    top_k = st.slider("Results", 1, 10, settings.num_search_results)

    if not query.strip():
        st.info(f"Enter a query to search {service.size} projects.")
        return

    results = service.search(query, top_k)
    if not results:
        st.warning("No relevant results found for your query. Try different wording.")
        return

    for result in results:
        st.markdown(f"**{result.rank}. {result.title}**")
        st.caption(f"relevance {result.score:.3f}")

    if service.manifest is not None:
        with st.expander("Index details"):
            st.write(
                {
                    "projects": service.size,
                    "model": service.manifest.embedding_model,
                    "built at": service.manifest.built_at,
                    "backend": service.manifest.backend,
                }
            )


main()
