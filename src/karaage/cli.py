"""Command line: `karaage <command>`."""

import argparse
import json
import logging
import sys
from pathlib import Path

import karaage
from karaage import __version__
from karaage.config import profile_from_env
from karaage.profile import load_profile


def download_models(embedding_model: str) -> None:
    """Fetch the models that are not installed as Python packages.

    The spaCy model `en_core_web_md` is a dependency of the package and is
    already installed. The benepar parser and the embedding model are
    downloaded to their libraries' usual caches (nltk_data and Hugging Face).
    """
    import benepar
    from sentence_transformers import SentenceTransformer
    from karaage.segmentation import load_nlp_pipeline

    print("Downloading the benepar model benepar_en3...")
    benepar.download("benepar_en3")
    print("Loading the NLP pipeline, which also fetches the tokenizer benepar uses...")
    load_nlp_pipeline()
    print(f"Downloading the embedding model {embedding_model}...")
    SentenceTransformer(embedding_model)
    print("All models are ready.")


class ProgressBarSafeHandler(logging.StreamHandler):
    """Writes log lines above the progress bars, which share stderr, instead of after them."""

    def emit(self, record):
        from tqdm import tqdm
        try:
            tqdm.write(self.format(record), file=self.stream)
        except Exception:
            self.handleError(record)


def turn_on_debug_logs() -> None:
    """Every Karaage logger at debug level, on stderr; other libraries' loggers stay as they are."""
    handler = ProgressBarSafeHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger = logging.getLogger("karaage")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)


def read_topic_anchor(path: Path) -> str:
    """The `topic_anchor` of an obs-topic-anchor output: a JSONL file of one line."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"{path}: a topic anchor file has one line, not {len(lines)}.")
    try:
        anchor = json.loads(lines[0]).get("topic_anchor")
    except (json.JSONDecodeError, AttributeError):
        raise ValueError(f"{path}: the line is not a JSON object.") from None
    if not isinstance(anchor, str) or not anchor.strip():
        raise ValueError(f"{path}: no topic_anchor text.")
    return anchor.strip()


def run(args, parser) -> int:
    """`karaage run`: one output per document of a JSONL file. Exit code 1 if a document failed."""
    from karaage.batch import InputError, parse_fields, read_documents, run_documents
    try:
        documents = read_documents(args.input, parse_fields(args.field))
    except (InputError, OSError) as e:
        parser.error(str(e))
    try:
        topic_anchor = read_topic_anchor(args.topic_anchor) if args.topic_anchor else None
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if args.verbose:
        turn_on_debug_logs()
    resources = karaage.setup(profile=args.profile)
    statuses = run_documents(documents, args.output, resources, report=args.report,
                             paraphrase=not args.no_paraphrase, narrator_statements=args.narrator_statements,
                             topic_anchor=topic_anchor, articulation=not args.no_articulation)
    return 1 if statuses["failed"] else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="karaage",
        description="Extract attributable statements from English texts.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser(
        "download-models",
        help="download the NLP and embedding models Karaage needs",
    )
    download.add_argument(
        "--profile",
        help="profile whose embedding model to download: a shipped profile name or a file "
             "(default: KARAAGE_PROFILE, or the default profile)",
    )

    run_parser = commands.add_parser(
        "run",
        help="run Karaage on a JSONL file of documents",
        description="Run Karaage on a JSONL file, one document per line with an id, a text, and optionally "
                    "a title, a published_at date and narrator_statements. Writes <id>.json per document, and <id>.html with --report. "
                    "Documents whose output is already ok are skipped, so running the same command again "
                    "resumes an interrupted run and retries the documents that failed. The backend comes "
                    "from KARAAGE_* environment variables or a .env file.",
    )
    run_parser.add_argument("--input", required=True, type=Path, help="the JSONL file")
    run_parser.add_argument("--output", required=True, type=Path, help="directory for the output files")
    run_parser.add_argument(
        "--profile",
        help="a shipped profile name or a file (default: KARAAGE_PROFILE, or the default profile)",
    )
    run_parser.add_argument("--report", action="store_true", help="also write the HTML report of each document")
    run_parser.add_argument(
        "--no-paraphrase", action="store_true",
        help="don't paraphrase statements too close to the source's wording, nor reject them for it; "
             "only for sources whose wording may be reproduced, e.g. in the public domain, never for Retriever data",
    )
    run_parser.add_argument(
        "--narrator-statements", action="store_true",
        help="also extract the statements of the text's own voice (base_author), and of the sources it "
             "only describes (kind unknown); a document's own "
             "narrator_statements field, true or false, overrides this",
    )
    run_parser.add_argument(
        "--topic-anchor", type=Path, metavar="FILE",
        help="the corpus's topic anchor, an output of obs-topic-anchor (its topic_anchor field is read): "
             "it guides which context rephrasing mentions, toward the centre of the corpus's discussion, "
             "and each valid statement is articulated with it",
    )
    run_parser.add_argument(
        "--no-articulation", action="store_true",
        help="with --topic-anchor, don't articulate the valid statements with the anchor (step 8)",
    )
    run_parser.add_argument(
        "--verbose", action="store_true",
        help="log each LLM call and the steps' internals on stderr; the logs contain the text",
    )
    run_parser.add_argument(
        "--field", action="append", default=[], metavar="FIELD=NAME",
        help="read FIELD (id, text, title, published_at or narrator_statements) from the input field NAME, "
             "e.g. --field published_at=date; can be repeated",
    )

    args = parser.parse_args(argv)
    if args.command == "download-models":
        profile = load_profile(args.profile or profile_from_env())
        download_models(profile.embedding_model)
    elif args.command == "run":
        return run(args, run_parser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
