#!/usr/bin/env python3
"""Derive group views of one complete run; retain provenance and task paths."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.report.resolve()
    data = json.loads(source.read_text())
    assert data["completed"] and data["all_pass"] and data["group"] == "all"
    assert len(data["cases"]) == len({c["tag"] for c in data["cases"]}) == 2400
    assert all(c["pass_check"] and c["reference_exact_equal"] and
               c["timing"]["summary"]["samples"] == 300 for c in data["cases"])
    groups = list(dict.fromkeys(c["group"] for c in data["cases"]))
    assert len(groups) == 8
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      protocol="Group view of one process; original case/batch indices and timestamps retained.")
    manifest = []
    for group in groups:
        path = args.output / f"{group}.json"
        assert not path.exists()
        view = copy.deepcopy(data)
        view["group"] = group
        view["derived_from"] = provenance
        view["cases"] = [c for c in view["cases"] if c["group"] == group]
        assert len(view["cases"]) == 300
        tags = {c["tag"] for c in view["cases"]}
        view["batch_plan"] = [b for b in view["batch_plan"] if tags.intersection(b)]
        view["batches"] = [b for b in view["batches"] if tags.intersection(b["tags"])]
        assert all(set(b).issubset(tags) for b in view["batch_plan"])
        assert [t for b in view["batch_plan"] for t in b] == [c["tag"] for c in view["cases"]]
        assert [b["tags"] for b in view["batches"]] == view["batch_plan"]
        for batch in view["batches"]:
            for item, key, digest in [(batch, "task_file", "task_sha256"),
                                      *((s, "file", "sha256") for s in batch["source_files"])]:
                raw = source.with_suffix("") / item[key]
                assert hashlib.sha256(raw.read_bytes()).hexdigest() == item[digest]
                item[key] = str(raw.resolve())
        view["raw_tasks"] = sum(b["raw_tasks"] for b in view["batches"])
        view["measured_tasks"] = sum(b["measured_tasks"] for b in view["batches"])
        assert view["measured_tasks"] == 90000
        path.write_text(json.dumps(view, indent=2) + "\n")
        manifest.append(dict(group=group, path=str(path.resolve()),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (args.output / "manifest.json").write_text(json.dumps(
        dict(source=provenance, groups=manifest), indent=2) + "\n")


if __name__ == "__main__":
    main()
