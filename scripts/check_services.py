"""Lightweight local availability monitor; stdlib only. No user/order data logged."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def check_endpoint(url: str, timeout: float = 5) -> dict:
    try:
        with urlopen(url, timeout=timeout) as response:
            return {"ok": 200 <= response.status < 300, "http_status": response.status}
    except HTTPError as exc:
        return {"ok": False, "http_status": exc.code}
    except (URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local Olist app readiness")
    parser.add_argument("--api", default="http://127.0.0.1:8000/health")
    parser.add_argument("--dashboard", default="http://127.0.0.1:8501/_stcore/health")
    args = parser.parse_args()
    services = {"api": check_endpoint(args.api), "dashboard": check_endpoint(args.dashboard)}
    print(json.dumps({"checked_at_utc": datetime.now(timezone.utc).isoformat(),
                      "services": services}, indent=2))
    if not all(item["ok"] for item in services.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
