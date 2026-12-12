#!/usr/bin/env python3
"""Suggest and apply explicitly approved merges of ModernBookNLP character IDs.

This is a VoxNovel-side postprocessor: it does not import or modify ModernBookNLP.
By default it only writes a CSV of exact proper-person-name collisions. No IDs
are merged unless --approved-merges supplies an explicit source-to-target map.
"""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

GENERIC_SINGLE_NAMES = {
    "mr", "mrs", "ms", "miss", "dr", "professor", "inspector", "officer",
    "detective", "constable", "sergeant", "sir", "madam", "maam",
}

def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    cleaned = []
    for char in value:
        category = unicodedata.category(char)
        if category[0] in {"L", "N"} or char in {"'", "’", "-"}:
            cleaned.append("'" if char == "’" else char)
        else:
            cleaned.append(" ")
    return " ".join("".join(cleaned).split())

def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        return list(reader.fieldnames or []), list(reader)

def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write the same unquoted tab-delimited format emitted by ModernBookNLP."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(fieldnames) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(field, "")) for field in fieldnames) + "\n")

def build_suggestions(entities: list[dict[str, str]],
                      quotes: list[dict[str, str]],
                      min_mentions_per_id: int = 1) -> list[dict[str, Any]]:
    if min_mentions_per_id < 1:
        raise ValueError("min_mentions_per_id must be at least 1")

    name_to_ids: dict[str, Counter] = defaultdict(Counter)
    display_forms: dict[str, Counter] = defaultdict(Counter)
    proper_count_by_id = Counter()
    quote_count_by_id = Counter(str(row.get("char_id", "0")) for row in quotes)

    for row in entities:
        coref = str(row.get("COREF", "0"))
        if coref == "0" or row.get("prop") != "PROP" or row.get("cat") != "PER":
            continue
        surface = str(row.get("text", "")).strip()
        normalized = normalize_name(surface)
        if not normalized or normalized in GENERIC_SINGLE_NAMES:
            continue
        name_to_ids[normalized][coref] += 1
        display_forms[normalized][surface] += 1
        proper_count_by_id[coref] += 1

    suggestions: list[dict[str, Any]] = []
    for normalized, counts in sorted(name_to_ids.items()):
        ids = sorted(
            (coref for coref, count in counts.items()
             if count >= min_mentions_per_id),
            key=lambda value: (int(value) if value.isdigit() else 10**18, value),
        )
        if len(ids) < 2:
            continue
        display = display_forms[normalized].most_common(1)[0][0]
        for left_index in range(len(ids)):
            for right_index in range(left_index + 1, len(ids)):
                left, right = ids[left_index], ids[right_index]
                suggestions.append({
                    "normalized_name": normalized,
                    "observed_name": display,
                    "left_coref_id": left,
                    "right_coref_id": right,
                    "left_mentions_of_name": counts[left],
                    "right_mentions_of_name": counts[right],
                    "left_all_proper_person_mentions": proper_count_by_id[left],
                    "right_all_proper_person_mentions": proper_count_by_id[right],
                    "left_quote_assignments": quote_count_by_id[left],
                    "right_quote_assignments": quote_count_by_id[right],
                    "name_token_count": len(normalized.split()),
                    "automatic_merge": False,
                    "review_warning": (
                        "Exact surface collision is only a merge candidate; it does not prove "
                        "that the mentions refer to the same person."
                    ),
                })
    return suggestions

def resolve_mapping(raw_mapping: dict[str, str],
                    known_ids: set[str],
                    suggestions: list[dict[str, Any]]) -> dict[str, str]:
    mapping = {str(source): str(target) for source, target in raw_mapping.items()}
    suggestion_pairs = {
        frozenset((row["left_coref_id"], row["right_coref_id"]))
        for row in suggestions
    }

    for source, target in mapping.items():
        if source == "0" or target == "0":
            raise ValueError("COREF=0 is an abstention and cannot be merged.")
        if source not in known_ids or target not in known_ids:
            raise ValueError(
                f"Merge {source}->{target} refers to an ID not present in the input files."
            )
        if source == target:
            raise ValueError(f"Merge {source}->{target} maps an ID to itself.")
        if frozenset((source, target)) not in suggestion_pairs:
            raise ValueError(
                f"No exact PROP/PER name collision supports merge {source}->{target}. "
                "Review aliases manually rather than forcing a surface-name merge."
            )

    resolved: dict[str, str] = {}
    for source in mapping:
        current = source
        seen = set()
        while current in mapping:
            if current in seen:
                raise ValueError(f"Cycle detected in approved merge map at ID {current}.")
            seen.add(current)
            current = mapping[current]
        resolved[source] = current
    return resolved

def merge_gender(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [record.get("g") for record in records if isinstance(record.get("g"), dict)]
    if not valid:
        return None
    totals = [max(0.0, float(g.get("total", 0.0) or 0.0)) for g in valid]
    weight_sum = sum(totals)
    labels = set()
    for g in valid:
        labels.update(((g.get("inference") or {}).keys()))
    if weight_sum:
        combined = {
            label: sum(
                float((g.get("inference") or {}).get(label, 0.0)) * weight
                for g, weight in zip(valid, totals)
            ) / weight_sum
            for label in labels
        }
    else:
        combined = {
            label: sum(float((g.get("inference") or {}).get(label, 0.0)) for g in valid) / len(valid)
            for label in labels
        }
    return {
        "inference": combined,
        "argmax": max(combined, key=combined.get) if combined else "",
        "max": max(combined.values()) if combined else 0.0,
        "total": weight_sum,
    }

def merge_character_records(records: list[dict[str, Any]], canonical_id: str) -> dict[str, Any]:
    base = next(
        (dict(record) for record in records if str(record.get("id")) == canonical_id),
        dict(records[0]),
    )
    base["id"] = int(canonical_id) if canonical_id.isdigit() else canonical_id
    base["count"] = sum(int(record.get("count", 0) or 0) for record in records)
    base["g"] = merge_gender(records)

    merged_mentions: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        for category, mentions in (record.get("mentions") or {}).items():
            for mention in mentions or []:
                merged_mentions[category][str(mention.get("n", ""))] += int(
                    mention.get("c", 0) or 0
                )
    base["mentions"] = {
        category: [
            {"n": name, "c": count}
            for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]
        for category, counts in merged_mentions.items()
    }

    list_keys = set()
    for record in records:
        for key, value in record.items():
            if isinstance(value, list) and all(
                isinstance(item, dict) and "i" in item for item in value
            ):
                list_keys.add(key)
    for key in list_keys:
        combined = []
        for record in records:
            combined.extend(record.get(key) or [])
        combined.sort(key=lambda item: int(item.get("i", 0)))
        base[key] = combined

    return base

def remap_book(book: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    characters = book.get("characters")
    if not isinstance(characters, list):
        raise ValueError("Book.book JSON has no characters array.")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in characters:
        old_id = str(record.get("id", ""))
        new_id = mapping.get(old_id, old_id)
        grouped[new_id].append(record)
    new_characters = [
        merge_character_records(records, canonical_id)
        for canonical_id, records in grouped.items()
    ]
    new_characters.sort(
        key=lambda record: (
            int(record["id"]) if str(record["id"]).isdigit() else 10**18,
            str(record["id"]),
        )
    )
    updated = dict(book)
    updated["characters"] = new_characters
    return updated

def apply_mapping(entities: list[dict[str, str]],
                  quotes: list[dict[str, str]],
                  book: dict[str, Any] | None,
                  mapping: dict[str, str]) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any] | None]:
    linked_entities = [dict(row) for row in entities]
    linked_quotes = [dict(row) for row in quotes]
    for row in linked_entities:
        old = str(row.get("COREF", "0"))
        row["COREF"] = mapping.get(old, old)
    for row in linked_quotes:
        old = str(row.get("char_id", "0"))
        row["char_id"] = mapping.get(old, old)
    linked_book = remap_book(book, mapping) if book is not None else None
    return linked_entities, linked_quotes, linked_book

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--book", type=Path,
                        help="Optional Book.book JSON; merged alongside entities/quotes.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-name-mentions-per-id", type=int, default=1)
    parser.add_argument("--approved-merges", type=Path,
                        help='JSON mapping of source COREF IDs to canonical target IDs, e.g. {"354":"255"}')
    args = parser.parse_args()

    entity_fields, entities = read_tsv(args.entities)
    quote_fields, quotes = read_tsv(args.quotes)
    suggestions = build_suggestions(
        entities, quotes, min_mentions_per_id=args.min_name_mentions_per_id
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "link_suggestions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = list(suggestions[0]) if suggestions else [
            "normalized_name", "observed_name", "left_coref_id", "right_coref_id",
            "left_mentions_of_name", "right_mentions_of_name", "automatic_merge",
            "review_warning",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(suggestions)

    print(f"Wrote {len(suggestions)} exact-name collision suggestions to "
          f"{args.output_dir / 'link_suggestions.csv'}")

    if not args.approved_merges:
        print("No merges applied. Review the CSV, prepare an approved JSON mapping, "
              "then rerun with --approved-merges.")
        return 0

    raw_mapping = json.loads(args.approved_merges.read_text(encoding="utf-8"))
    if not isinstance(raw_mapping, dict):
        raise ValueError("--approved-merges must contain a JSON object.")
    book = json.loads(args.book.read_text(encoding="utf-8")) if args.book else None
    known_ids = {str(row.get("COREF", "0")) for row in entities}
    if book:
        known_ids.update(str(record.get("id", "")) for record in book.get("characters", []))
    mapping = resolve_mapping(raw_mapping, known_ids, suggestions)
    linked_entities, linked_quotes, linked_book = apply_mapping(
        entities, quotes, book, mapping
    )

    stem = args.entities.name
    if stem.endswith(".entities"):
        book_id = stem[:-len(".entities")]
    else:
        book_id = args.entities.stem
    write_tsv(args.output_dir / f"{book_id}.linked.entities", entity_fields, linked_entities)
    write_tsv(args.output_dir / f"{book_id}.linked.quotes", quote_fields, linked_quotes)
    if linked_book is not None:
        (args.output_dir / f"{book_id}.linked.book").write_text(
            json.dumps(linked_book, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    (args.output_dir / "approved_remap.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Applied {len(mapping)} approved ID remaps. Original ModernBookNLP outputs were not changed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
