"""Local-only command surface for manual snapshot and create-only write actions."""

from __future__ import annotations

import sqlite3
import subprocess
from contextlib import closing

from ..config import load_config
from ..db import StateLedger
from .agent import check_local_write, plan_write, write_record
from .local_api import LocalZotero
from .preflight import check_parent
from .reading import KINDS, ORIGINS, refresh, refresh_all, search_records
from .roles import ROLES, set_pdf_role


def register(sub):
    reading = sub.add_parser(
        "reading",
        help="Check a Zotero parent, manage PDF roles or read notes explicitly.",
    )
    commands = reading.add_subparsers(dest="reading_command", required=True)
    status = commands.add_parser(
        "status",
        help="Probe the Zotero Desktop Local API without opening the RAG database.",
    )
    status.add_argument(
        "--check-write",
        action="store_true",
        help="Also check existing local CLI authorization without writing.",
    )
    check = commands.add_parser(
        "check",
        help="Compare Local API, SQLite and ledger without scanning or ingesting.",
    )
    check.add_argument("--parent-key", required=True)
    update = commands.add_parser(
        "refresh", help="Replace reading snapshots in RAG only."
    )
    scope = update.add_mutually_exclusive_group(required=True)
    scope.add_argument("--parent-key")
    scope.add_argument(
        "--all",
        action="store_true",
        help="Include historical readings in the personal library.",
    )
    role = commands.add_parser(
        "role",
        help="Confirm a scanned PDF role and optionally pair a verified bilingual copy.",
    )
    role.add_argument("--attachment-key", required=True)
    role.add_argument("--role", choices=ROLES, required=True)
    role.add_argument("--original-attachment-key")
    search = commands.add_parser(
        "search", help="Search only cached notes and annotations."
    )
    search.add_argument("--query", default="")
    search.add_argument("--parent-key")
    search.add_argument("--attachment-key")
    search.add_argument("--page", type=int)
    search.add_argument("--kind", choices=KINDS)
    search.add_argument("--origin", choices=ORIGINS)
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--offset", type=int, default=0)
    get = commands.add_parser(
        "get", help="Expand a single reading record by Zotero key."
    )
    get.add_argument("--record-key", required=True)
    for name in ("note", "annotate"):
        write = commands.add_parser(
            name, help="Plan a new [AI] record. Requires --execute to create in Zotero."
        )
        write.add_argument("--parent-key", required=True)
        write.add_argument(
            "--text", required=True, help="A brief note or annotation comment."
        )
        write.add_argument(
            "--execute",
            action="store_true",
            help="Create once with local zotero-cli and verify.",
        )
        if name == "annotate":
            write.add_argument("--attachment-key", required=True)
            write.add_argument("--page", type=int, required=True)
            mode = write.add_mutually_exclusive_group()
            mode.add_argument(
                "--selection",
                help="Exact unique selection in this PDF's native text layer.",
            )
            mode.add_argument(
                "--note",
                nargs=2,
                type=float,
                metavar=("X", "Y"),
                help="Verified normalized sticky-note point.",
            )
            mode.add_argument(
                "--rect",
                nargs=4,
                type=float,
                metavar=("X", "Y", "W", "H"),
                help="Verified normalized area.",
            )
            write.add_argument(
                "--underline",
                action="store_true",
                help="Underline instead of highlighting the selection.",
            )


def execute(args, emit):
    options = vars(args).copy()
    options.pop("command")
    command = options.pop("reading_command")
    if command == "status":
        result = LocalZotero().status(
            check_write=check_local_write if args.check_write else None
        )
        emit(result)
        return 0 if result["ok"] else 1
    try:
        paths = load_config(options.pop("config")).paths
        if command == "check":
            result = check_parent(paths, **options)
        elif command in ("note", "annotate") and not args.execute:
            # Plans are safe even before the first RAG migration or scan.
            options.pop("execute")
            snapshot = LocalZotero().snapshot(options.pop("parent_key"))
            result = plan_write(snapshot, paths.zotero_storage, **options)
        else:
            with closing(StateLedger(paths.state_db)) as ledger:
                if command == "role":
                    result = set_pdf_role(ledger, **options)
                elif command == "refresh":
                    result = (
                        refresh_all(ledger)
                        if args.all
                        else refresh(ledger, args.parent_key)
                    )
                elif command in ("search", "get"):
                    result = search_records(ledger, **options)
                else:
                    result = write_record(ledger, paths.zotero_storage, **options)
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        emit({"ok": False, "error": str(exc)})
        return 1
    emit(result)
    if command == "get" and not result["records"]:
        return 1
    if getattr(args, "execute", False) and result.get("status") != "created":
        return 1
    return 0
