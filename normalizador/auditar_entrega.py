"""Verifica manifiestos de normalización y mide el solapamiento de dos vistas locales."""
import argparse
import json
from collections import Counter
from pathlib import Path

from normalizar_datasets import file_sha256


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def review_exports(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    versions = manifest["dataset_versions"]
    if set(versions) != set(manifest["counts_by_dataset"]):
        raise ValueError(f"Hay conjuntos sin versión en {manifest_path}")
    for name, version in versions.items():
        for export in version["exports"].values():
            if file_sha256(base / export["file"]) != export["sha256"]:
                raise ValueError(f"La huella de {export['file']} no coincide")
        rows = read_jsonl(base / version["exports"]["jsonl"]["file"])
        scores, without_score, without_answer = 0, 0, 0
        for row in rows:
            scores += row["score"] is not None
            without_score += row["score"] is None
            without_answer += row["answer_text"] is None
        if scores + without_score != version["records"] or version["records"] != manifest["counts_by_dataset"][name]:
            raise ValueError(f"El conteo de {name} no coincide")
        quality = version.get("quality")
        version["quality"] = {key: quality[key] for key in ("counts", "preprocessing") if key in quality} if quality else None
        version.update(with_score=scores, without_score=without_score, without_answer=without_answer)
    return versions


def view_signature(row):
    texts, targets = row["texts"], row["targets"]
    return (texts.get("question"), texts.get("candidate_answer"), targets.get("answer_text"), targets.get("score"))


def compare_views(left, right):
    a, b = (Counter(view_signature(row) for row in read_jsonl(path)) for path in (left, right))
    return {"left": left.parent.name, "right": right.parent.name,
            "fields": ["question", "candidate_answer", "reference_answer", "score"],
            "left_records": sum(a.values()), "right_records": sum(b.values()),
            "matching_records": sum((a & b).values()), "left_only": sum((a - b).values()),
            "right_only": sum((b - a).values()), "equal_multisets": a == b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--views", type=Path, nargs=2, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    versions = {}
    for manifest in args.manifests:
        versions.update(review_exports(manifest))
    report = {"dataset_count": len(versions), "record_count": sum(v["records"] for v in versions.values()),
              "datasets": versions, "views_overlap": compare_views(*args.views)}
    serialized = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(serialized, encoding="utf-8")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
