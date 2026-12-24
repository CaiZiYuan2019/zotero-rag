"""Bounded inspection. Never initialize or migrate the inspected database."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

MAX_BYTES = 65536
PRESETS = {
    "attachments": "SELECT attachment_key,parent_key,title,classification FROM attachments ORDER BY attachment_key",
    "jobs": "SELECT job_id,attachment_key,state,pdf_sha256 FROM extract_jobs ORDER BY updated_at DESC",
    "documents": """SELECT n.document_id,n.attachment_key,n.chunk_count,n.image_count,e.pdf_sha256
                    FROM normalized_artifacts n LEFT JOIN extract_jobs e ON e.job_id=n.extract_job_id
                    ORDER BY n.document_id""",
    "indexes": "SELECT profile_name,document_count,active_version FROM vector_indexes",
    "duplicates": """WITH docs AS (
        SELECT lower(e.pdf_sha256) digest,n.document_id,n.attachment_key,a.classification
        FROM normalized_artifacts n JOIN extract_jobs e ON e.job_id=n.extract_job_id
        LEFT JOIN attachments a ON a.attachment_key=n.attachment_key
        WHERE length(e.pdf_sha256)=64 AND e.pdf_sha256 NOT GLOB '*[^0-9a-fA-F]*')
        SELECT * FROM docs WHERE digest IN
        (SELECT digest FROM docs GROUP BY digest HAVING count(*)>1)
        ORDER BY digest,document_id""",
}


def bounded(data):
    if len(json.dumps(data, ensure_ascii=False).encode()) > MAX_BYTES:
        raise ValueError("output exceeds 64 KiB, narrow the selection")
    return data


def inspect_json(data, path="", limit=20):
    if not 1 <= limit <= 200:
        raise ValueError("limit must be 1..200")
    for key in path.split(".") if path else ():
        if not isinstance(data, (list, dict)):
            raise ValueError("cannot descend through a scalar")
        data = data[int(key)] if isinstance(data, list) else data[key]
    info = {"type": type(data).__name__}
    if isinstance(data, (dict, list)):
        info.update(length=len(data), truncated=len(data) > limit)
    if isinstance(data, dict):
        info["keys"] = list(data)[:limit]
    else:
        info["value"] = data[:limit] if isinstance(data, list) else data
    return bounded(info)


def authorize(action, arg, function, database, origin):
    if action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function in {
        "count", "min", "max", "sum", "avg", "length", "lower", "upper", "coalesce",
        "glob", "like", "substr", "json_extract", "json_array_length", "typeof",
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def inspect_db(file, view="schema", limit=20, *, sql=None, params=()):
    if not 1 <= limit <= 200:
        raise ValueError("limit must be 1..200")
    uri = Path(file).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=3)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4 << 20)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
        if sql is None and view == "schema":
            rows = db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            names = [r[0] for r in rows.fetchmany(limit + 1)]
            return bounded({"tables": {name: [r[1] for r in db.execute(
                "SELECT * FROM pragma_table_info(?)", (name,))] for name in names[:limit]},
                "truncated": len(names) > limit})
        db.set_authorizer(authorize)
        ticks = iter(range(5000))
        db.set_progress_handler(lambda: next(ticks, None) is None, 1000)
        if sql is not None and not sql.lstrip().lower().startswith(("select", "with")):
            raise ValueError("expected SELECT or WITH")
        cursor = db.execute(PRESETS[view] if sql is None else sql, params)
        if cursor.description is None:
            raise ValueError("expected a result set")
        columns = [d[0] for d in cursor.description]
        rows = []
        for row in cursor:
            if len(rows) == limit:
                return bounded({"columns": columns, "rows": rows, "truncated": True})
            rows.append(row)
            bounded(rows)
        return bounded({"columns": columns, "rows": rows, "truncated": False})


def find_rg():
    system = shutil.which("rg")
    if system:
        return system
    local = Path(__file__).resolve().parents[2] / "tools" / "rg.exe"
    return str(local) if sys.platform == "win32" and local.is_file() else None


def find_lines(file, pattern, limit):
    if not pattern or "\n" in pattern or not 1 <= limit <= 200:
        raise ValueError("expected a nonempty single-line pattern and limit 1..200")
    rg = find_rg()
    if rg:
        proc = subprocess.run([rg, "--no-config", "--color=never", "-n", "-F", "-m", str(limit+1),
                               "--", pattern, str(file.resolve())], capture_output=True)
        if proc.returncode not in (0, 1):
            raise ValueError(proc.stderr.decode(errors="replace")[:500])
        hits = proc.stdout.decode().splitlines()
    else:
        hits = []
        with file.open(encoding="utf-8-sig") as stream:
            for i, line in enumerate(stream, 1):
                if pattern in line:
                    hits.append(f"{i}:{line.rstrip(chr(10))}")
                    if len(hits) > limit:
                        break
    return bounded({"matches": hits[:limit], "truncated": len(hits) > limit})


def register(sub):
    for name in ("inspect-json", "inspect-sqlite", "inspect-duplicates", "find-lines"):
        parser = sub.add_parser(name)
        parser.add_argument("--limit", type=int, default=20)
        if name == "inspect-json":
            parser.add_argument("file", type=Path)
            parser.add_argument("--path", default="")
        elif name == "find-lines":
            parser.add_argument("file", type=Path)
            parser.add_argument("pattern")
        else:
            parser.add_argument("--db", type=Path)
            if name == "inspect-sqlite":
                group = parser.add_mutually_exclusive_group()
                group.add_argument("--view", choices=["schema", *PRESETS], default="schema")
                group.add_argument("--sql")
                parser.add_argument("--params", default="[]")


def run(args):
    if args.command == "inspect-json":
        return inspect_json(json.loads(args.file.read_text(encoding="utf-8-sig")), args.path, args.limit)
    if args.command == "find-lines":
        return find_lines(args.file, args.pattern, args.limit)
    db = args.db
    if db is None:
        from .config import load_config
        db = load_config(args.config).paths.state_db
    if args.command == "inspect-duplicates":
        return inspect_db(db, "duplicates", args.limit)
    return inspect_db(db, args.view, args.limit, sql=args.sql, params=json.loads(args.params))


def execute(args):
    try:
        output = run(args)
        status = 0
    except (sqlite3.Error, OSError, LookupError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        output = {"error": str(exc)[:500]}
        status = 1
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    register(parser.add_subparsers(dest="command", required=True))
    return execute(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
