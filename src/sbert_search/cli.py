"""Command line entry points - the interface Jenkins actually drives.

Exit codes are the contract. The original pipeline decided whether to deploy by
running ``tail -n 1 log.txt`` and string-matching the output, which meant any
extra line of logging (a warning, a progress bar, a stray print) silently
changed the deploy decision. Every command here signals through its exit code:

    0  success / no action needed
    1  the operation failed
    2  a monitored change was detected (drift found)
    3  validation failed - do not deploy
"""

from __future__ import annotations

import argparse
import logging
import sys

from sbert_search.config import get_settings
from sbert_search.logging_setup import configure_logging

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CHANGE_DETECTED = 2
EXIT_VALIDATION_FAILED = 3

logger = logging.getLogger("sbert_search")


def _cmd_build(args: argparse.Namespace) -> int:
    from sbert_search.pipeline.build import build_index

    result = build_index(get_settings(), index_backend=args.index_backend)
    logger.info(
        "Built %d projects (dim=%d, model=%s, backend=%s) -> %s",
        result.num_projects,
        result.dimension,
        result.embedding_model,
        result.index_backend,
        result.index_path,
    )
    return EXIT_OK


def _cmd_search(args: argparse.Namespace) -> int:
    from sbert_search.pipeline.search import load_search_service

    settings = get_settings()
    service = load_search_service(settings)
    # `is None`, not `or`: `--top-k 0` is falsy, so `or` silently replaced it
    # with the default instead of reporting it as invalid.
    top_k = settings.num_search_results if args.top_k is None else args.top_k
    results = service.search(args.query, top_k)
    if not results:
        print("No relevant results found.")
        return EXIT_OK
    for result in results:
        print(f"{result.rank}. [{result.score:.3f}] {result.title}")
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    from sbert_search.pipeline.validate import validate_from_disk

    report = validate_from_disk(get_settings(), seed=args.seed)
    for failure in report.failures:
        logger.warning("%s", failure)
    # Kept for humans reading the Jenkins console log; the gate uses the code.
    print(report.summary())
    return EXIT_OK if report.passed else EXIT_VALIDATION_FAILED


def _cmd_monitor(_: argparse.Namespace) -> int:
    from sbert_search.pipeline.monitor import monitor

    report = monitor(get_settings())
    print(report.summary())
    if report.update_required:
        details = report.details()
        if details:
            print(details)
        return EXIT_CHANGE_DETECTED
    return EXIT_OK


def _cmd_check_index(_: argparse.Namespace) -> int:
    """Verify the artifacts on disk are consistent, without running a query."""
    from sbert_search.pipeline.search import load_search_service

    service = load_search_service(get_settings())
    manifest = service.manifest
    print(f"Index OK: {service.size} projects")
    if manifest is not None:
        print(f"  model      : {manifest.embedding_model}")
        print(f"  dimension  : {manifest.dimension}")
        print(f"  normalized : {manifest.normalized}")
        print(f"  text       : {manifest.text_backend}")
        print(f"  backend    : {manifest.backend}")
        print(f"  built at   : {manifest.built_at}")
    return EXIT_OK


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the FastAPI service. Blocks until interrupted."""
    try:
        import uvicorn
    except ImportError:
        logger.error("uvicorn is not installed. Install the API extra: pip install -e '.[api]'")
        return EXIT_ERROR

    settings = get_settings()
    uvicorn.run(
        "sbert_search.api.asgi:app",
        host=args.host or settings.api_host,
        port=args.port or settings.api_port,
        reload=args.reload,
    )
    return EXIT_OK


def _positive_int(raw: str) -> int:
    """argparse type for counts that are meaningless at zero or below."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or greater, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sbert-search",
        description="Build, query and validate the SBERT/FAISS project search index.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build the search index from the configured source")
    build.add_argument(
        "--index-backend",
        choices=["auto", "faiss", "numpy"],
        default="auto",
        help="'auto' uses faiss when installed and falls back to an exact numpy index",
    )
    build.set_defaults(func=_cmd_build)

    search = subparsers.add_parser("search", help="query the built index")
    search.add_argument("query")
    search.add_argument(
        "--top-k",
        type=_positive_int,
        default=None,
        help="number of results (default: SEARCH_NUM_SEARCH_RESULTS)",
    )
    search.set_defaults(func=_cmd_search)

    validate = subparsers.add_parser(
        "validate", help="deploy gate: exit 3 if the rebuilt index must not ship"
    )
    validate.add_argument("--seed", type=int, default=0, help="seed for probe sampling")
    validate.set_defaults(func=_cmd_validate)

    monitor = subparsers.add_parser(
        "monitor", help="data drift check: exit 2 if the upstream data has changed"
    )
    monitor.set_defaults(func=_cmd_monitor)

    check = subparsers.add_parser("check-index", help="verify index/mappings/manifest consistency")
    check.set_defaults(func=_cmd_check_index)

    serve = subparsers.add_parser("serve", help="run the FastAPI search service")
    serve.add_argument("--host", default=None, help="default: SEARCH_API_HOST")
    serve.add_argument("--port", type=_positive_int, default=None, help="default: SEARCH_API_PORT")
    serve.add_argument("--reload", action="store_true", help="auto-reload on code changes (dev)")
    serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)
    try:
        return int(args.func(args))
    except Exception as exc:  # top-level boundary: turn any failure into an exit code
        logger.error("%s: %s", type(exc).__name__, exc)
        logger.debug("traceback", exc_info=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
