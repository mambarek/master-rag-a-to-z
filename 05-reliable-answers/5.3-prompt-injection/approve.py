"""New in 5.3, excursion: a person approves the files after reading them."""
import hashlib
import json
from pathlib import Path

from load import HANDBOOK

APPROVAL = Path(__file__).with_name("approval.json")


def checksum(file):
    """SHA-256 over the content: if one character changes, the checksum changes."""
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    approved = {file.name: checksum(file) for file in sorted(Path(HANDBOOK).glob("*.md"))}
    APPROVAL.write_text(json.dumps(approved, indent=2), encoding="utf-8")
    print(f"{len(approved)} files approved")


if __name__ == "__main__":
    main()
