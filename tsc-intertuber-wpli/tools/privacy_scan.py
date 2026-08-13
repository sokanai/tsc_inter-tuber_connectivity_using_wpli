from __future__ import annotations

from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt", ".csv", ".tsv", ".yml", ".yaml"}
EXCLUDE = {Path(__file__).resolve()}

# Patterns are assembled in pieces so the scanner does not flag its own source.
PATTERNS = {
    "study-style patient identifier": re.compile("P" + r"t\d+_[A-Za-z]{2}"),
    "Windows user directory": re.compile(r"[A-Za-z]:\\Users\\", re.I),
    "study workstation path": re.compile("UCLA" + "_desktop", re.I),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}


def main() -> int:
    findings: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.resolve() in EXCLUDE or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{path.relative_to(ROOT)}:{line}: {label}: {match.group(0)}")

    if findings:
        print("Potential privacy/local-environment strings found:")
        print("\n".join(findings))
        return 1
    print("Privacy scan passed: no configured identifiers, local paths, or email addresses found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
