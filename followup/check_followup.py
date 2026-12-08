"""Check the follow-up snapshot with the standard library: file checksums and frozen-protocol prefixes.

Run from the repository root:  python3 -B followup/check_followup.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    listed = set()
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (HERE / name).resolve()
        assert path.is_relative_to(HERE) and path not in listed, name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        listed.add(path)
    present = {p.resolve() for p in HERE.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"
               and "__pycache__" not in p.parts}
    assert present == listed, sorted(str(p.relative_to(HERE)) for p in present ^ listed)
    print(f"followup/: checksums matched for {len(listed)} files, none missing or unlisted.")

    doc = json.loads((HERE / "_campaign" / "protocol_freezes.json").read_text(encoding="utf-8"))
    for entry in doc["protocols"]:
        data = (ROOT / entry["protocol"]).read_bytes()
        prefix = data[: entry["frozen_prefix_bytes"]]
        assert prefix.endswith(b"\n## Amendments\n"), entry["protocol"]
        assert hashlib.sha256(prefix).hexdigest() == entry["frozen_prefix_sha256"], entry["protocol"]
        print(f"{entry['arxiv_id']}: PROTOCOL.md matches its frozen text "
              f"(private commit {entry['freeze_commit'][:7]}, {entry['freeze_commit_time_utc']}); "
              f"{len(data) - len(prefix)} bytes of amendments follow.")
    print("Follow-up snapshot checks passed.")


if __name__ == "__main__":
    main()
