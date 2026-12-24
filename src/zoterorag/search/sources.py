"""Select ranked evidence without letting archived or duplicate copies consume slots."""
from collections import defaultdict
import re

from .identity import document_identities


def source_catalog(ledger):
    artifacts, statuses = ledger.retrieval_sources()
    identities = document_identities(ledger, (r["document_id"] for r in artifacts))
    hashes = {}
    groups = defaultdict(list)
    for row in artifacts:
        digest = row["pdf_sha256"] or ""
        if not re.fullmatch("[0-9a-fA-F]{64}", digest):
            continue
        key = row["document_id"]
        identity = identities[key]
        hashes[key] = digest.lower()
        groups[digest.lower()].append({
            "document_id": key, "attachment_key": identity.attachment_key,
            "parent_key": identity.parent_item_key,
            "classification": statuses.get(identity.attachment_key),
        })
    return statuses, hashes, groups


def select_hits(ledger, hits, limit, include_duplicate_sources):
    statuses, hashes, groups = source_catalog(ledger)
    selected = []
    representatives = {}
    if not include_duplicate_sources and any(len(g) > 1 for g in groups.values()):
        hits = list(hits)
        best = {}
        for row, identity in hits:
            key = identity.document_id
            digest = hashes.get(key)
            status = statuses.get(identity.attachment_key)
            if digest and len(groups[digest]) > 1 and status != "deleted":
                rank = (status != "included_auto", -row["score"], identity.attachment_key or key, key)
                if digest not in best or rank < best[digest]:
                    best[digest] = rank
        representatives = {digest: rank[-1] for digest, rank in best.items()}
    for row, identity in hits:
        if len(selected) >= limit:
            break
        if statuses.get(identity.attachment_key) == "deleted":
            continue
        key = identity.document_id
        digest = hashes.get(key)
        metadata = dict(row.get("metadata") or {})
        if digest is None:
            metadata["dedup_warning"] = "missing_pdf_sha256"
        elif len(groups[digest]) > 1:
            if not include_duplicate_sources and representatives[digest] != key:
                continue
            metadata["duplicate_sources"] = [s for s in groups[digest] if s["document_id"] != key]
        selected.append(({**row, "metadata": metadata}, identity))
    return selected
