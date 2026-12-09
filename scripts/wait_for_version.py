"""Wait until a deployed API announces a given model version on /health.

    python3 scripts/wait_for_version.py https://<service>.onrender.com 20261207-101612

Used by the CI deploy job after triggering a deployment: retries through cold starts,
errors and the previous version until the timeout, then exits 1. Standard library only,
so it runs on the CI runner without installing the project.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def served_version(health_url: str) -> str:
    """The version /health announces, or a short description of why there is none."""
    try:
        with urllib.request.urlopen(health_url, timeout=30) as response:
            return json.load(response).get("version") or "no version in /health"
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:  # HTTPError is a URLError
        return f"no answer ({exc})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="public URL of the service")
    parser.add_argument("version", help="expected model version id")
    parser.add_argument("--timeout", type=float, default=300, help="seconds (cold start ~1 min)")
    parser.add_argument("--interval", type=float, default=10, help="seconds between attempts")
    args = parser.parse_args(argv)

    health_url = args.url.rstrip("/") + "/health"
    deadline = time.monotonic() + args.timeout
    while True:
        seen = served_version(health_url)
        print(f"{health_url}: {seen}", flush=True)
        if seen == args.version:
            print(f"{args.url} serves version {args.version}")
            return
        if time.monotonic() >= deadline:
            sys.exit(
                f"{args.url} does not serve version {args.version} after {args.timeout:g} s "
                f"(last seen: {seen})"
            )
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
