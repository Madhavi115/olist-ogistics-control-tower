"""Opt-in, conservative patch for Streamlit API URL defaults in Docker.

Does not modify application architecture, API endpoints, or SQLite data.
Run from repository root; review git diff afterward.
"""
from __future__ import annotations

import argparse
from pathlib import Path

FILES = (
    "dashboard/app.py",
    "dashboard/pages/Operations_Review.py",
    "dashboard/pages/Business_Assistant.py",
)
OLD = '"http://127.0.0.1:8000"'
NEW = 'os.environ.get("OLIST_API_URL", "http://127.0.0.1:8000")'


def patch_source(source: str) -> tuple[str, bool]:
    """Patch just the known Streamlit URL default; safely repeatable."""
    if NEW in source:
        return source, False
    if OLD not in source:
        raise ValueError("Expected localhost API default not found; inspect file manually")
    if "from __future__ import annotations" not in source:
        raise ValueError("Future import not found; inspect file manually")
    result = source.replace(OLD, NEW, 1)
    if "import os\n" not in result:
        result = result.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\n\nimport os\n",
            1,
        )
    return result, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Set Streamlit API defaults via OLIST_API_URL")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true", help="Check paths without changing files")
    args = parser.parse_args()
    targets = [args.root / name for name in FILES]
    missing = [str(path) for path in targets if not path.is_file()]
    if missing:
        raise SystemExit("Missing dashboard pages: " + ", ".join(missing))
    changes: list[tuple[Path, str]] = []
    for path in targets:
        try:
            updated, changed = patch_source(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise SystemExit(f"{path}: {exc}") from exc
        if changed:
            changes.append((path, updated))
    if args.check:
        print(f"Ready: {len(changes)} files need patching")
        return
    for path, content in changes:
        path.write_text(content, encoding="utf-8")
        print(f"Updated {path}")
    print("Dashboard API URL configuration complete. Review git diff before committing.")


if __name__ == "__main__":
    main()
