"""Build local historical supply-chain marts from public Olist CSVs or ZIP."""

from __future__ import annotations

import argparse
import json

from olist_logistics.supply_chain_intelligence import build_marts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--zip", dest="zip_path", help="Path to archive.zip")
    input_group.add_argument("--data-dir", help="Directory with extracted Olist CSVs")
    parser.add_argument("--output-dir", default="artifacts/supply_chain_marts")
    args = parser.parse_args()
    summary = build_marts(zip_path=args.zip_path, data_dir=args.data_dir,
                          output_dir=args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
