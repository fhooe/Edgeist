#!/usr/bin/env python3
"""Files of a vendor that a board's firmware needs and this repository does not carry.

Some parts of a vendor's software are not under an open-source licence (Infineon's end user
licence agreement), or are binaries without source (the firmware of a WLAN chip, the MAC and
radio libraries of a WLAN stack). The repository does not redistribute them. A board that needs
such files has a script `boards/<board>/tools/fetch_drivers.py`, which names where they come
from and calls main() here:

    python3 boards/<board>/tools/fetch_drivers.py           # fetch what is missing
    python3 boards/<board>/tools/fetch_drivers.py --check   # only say what is missing

Each library comes from the vendor's own repository, at the release the board was written for.
Only the files named in `boards/<board>/drivers/fetched.sha256` are taken, and each one is
checked against its SHA-256 sum there, before it is copied and again afterwards: a file that
is not the one the board was written for is refused. Needs git 2.25 or newer and access to the
vendor's repository. Whoever runs a fetch accepts the vendor's licence of the files.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile


def read_manifest(manifest: str, sources: dict[str, tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    """Library -> [(SHA-256, path inside the library)], from the lines '<sum>  <library>/<path>'."""
    files: dict[str, list[tuple[str, str]]] = {}
    with open(manifest, encoding="utf-8") as lines:
        for line in lines:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            digest, path = line.split("  ", 1)
            library, inside = path.split("/", 1)
            if library not in sources:
                sys.exit(f"{manifest}: no source is known for '{library}'")
            files.setdefault(library, []).append((digest, inside))
    return files


def sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def state(drivers: str, library: str, files: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """What of a library is not as the manifest says: [(path, 'missing' or 'differs')]."""
    wrong = []
    for digest, inside in files:
        path = os.path.join(drivers, library, inside)
        if not os.path.isfile(path):
            wrong.append((inside, "missing"))
        elif sha256(path) != digest:
            wrong.append((inside, "differs"))
    return wrong


def git(*arguments: str, cwd: str | None = None) -> None:
    result = subprocess.run(["git", *arguments], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"git {' '.join(arguments[:3])} ... failed:\n{result.stderr.strip()}")


def fetch(drivers: str, manifest: str, library: str, source: tuple[str, str], files: list[tuple[str, str]]) -> None:
    url, tag = source
    with tempfile.TemporaryDirectory(prefix=f"edgeist-{library}-") as work:
        clone = os.path.join(work, "clone")
        # A partial clone of one commit; the sparse checkout then downloads only the listed files.
        git("clone", "--quiet", "--filter=blob:none", "--sparse", "--depth", "1", "--branch", tag, url, clone)
        git("sparse-checkout", "set", "--no-cone", *("/" + inside for _, inside in files), cwd=clone)
        for digest, inside in files:
            source_file = os.path.join(clone, inside)
            if not os.path.isfile(source_file):
                sys.exit(f"{library} {tag} has no file {inside}")
            if sha256(source_file) != digest:
                sys.exit(f"{library} {tag}: {inside} is not the file of {os.path.relpath(manifest)}")
            target = os.path.join(drivers, library, inside)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(source_file, target)


def main(description: str, script: str, sources: dict[str, tuple[str, str]], argv: list[str] | None = None) -> int:
    """The command line of a board's fetch_drivers.py. `script` is that file: the board's drivers
    are in ../drivers beside its directory, the manifest is drivers/fetched.sha256. `sources` is
    library (its directory under drivers/) -> (repository, release tag)."""
    drivers = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(script))), "drivers")
    manifest = os.path.join(drivers, "fetched.sha256")
    parser = argparse.ArgumentParser(description=description.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="say what is missing or differs and fetch nothing")
    arguments = parser.parse_args(argv)
    missing = 0
    for library, files in read_manifest(manifest, sources).items():
        url, tag = sources[library]
        wrong = state(drivers, library, files)
        if not wrong:
            print(f"{library}: {len(files)} file{'' if len(files) == 1 else 's'} of {tag} {'is' if len(files) == 1 else 'are'} there")
            continue
        if arguments.check:
            missing += 1
            listed = ", ".join(f"{path} ({what})" for path, what in wrong[:3])
            print(f"{library}: {len(wrong)} of {len(files)} files of {tag} missing or different: {listed}{', ...' if len(wrong) > 3 else ''}")
            continue
        print(f"{library}: fetching {len(files)} file{'' if len(files) == 1 else 's'} of {tag} from {url}")
        fetch(drivers, manifest, library, sources[library], files)
        wrong = state(drivers, library, files)
        if wrong:
            sys.exit(f"{library}: still wrong after the fetch: {wrong[:3]}")
        print(f"{library}: {len(files)} file{'' if len(files) == 1 else 's'} of {tag} {'is' if len(files) == 1 else 'are'} there")
    if missing:
        sys.exit(f"{missing} librar{'y' if missing == 1 else 'ies'} incomplete: run {os.path.relpath(script)} without --check")
    return 0


if __name__ == "__main__":
    print(__doc__)
