#!/usr/bin/env python
"""Release check C: the GitHub repository must still be private.

Makes exactly the two unauthenticated HTTPS requests the release
process allows: a GET of ``https://github.com/richardharnisch/sat-cascade``
and of ``https://api.github.com/repos/richardharnisch/sat-cascade``.
No token, no cookie, no git credentials are used or read.

GitHub answers 404 to an anonymous request for a private (or
nonexistent) repository and 200 for a public one.  Prints
``PRIVATE (404 to anonymous)`` or ``PUBLIC`` (plus a RESULT line for
scripts/release/check_all.sh) and exits 1 if the repository is public,
2 if the answer could not be determined (network error, unexpected
status).
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request

HTML_URL = "https://github.com/richardharnisch/sat-cascade"
API_URL = "https://api.github.com/repos/richardharnisch/sat-cascade"
TIMEOUT_S = 20.0
USER_AGENT = "sat-cascade-release-check/1.0 (anonymous visibility probe)"


def fetch_status(url: str, timeout: float = TIMEOUT_S) -> int | None:
    """HTTP status of an unauthenticated GET, or None on a network error."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def verdict(html_status: int | None, api_status: int | None) -> str:
    """'public', 'private' or 'indeterminate' from the two statuses."""
    if html_status == 200 or api_status == 200:
        return "public"
    if html_status == 404 and api_status in (404, None):
        return "private"
    if html_status is None and api_status == 404:
        return "private"
    return "indeterminate"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parser.parse_args(argv)

    started = time.time()
    html_status = fetch_status(HTML_URL)
    api_status = fetch_status(API_URL)
    elapsed = round(time.time() - started, 1)
    print(f"github.com status: {html_status}  "
          f"api.github.com status: {api_status}  ({elapsed} s)")

    v = verdict(html_status, api_status)
    if v == "public":
        print("PUBLIC")
        print("RESULT: FAIL the repository is publicly visible")
        return 1
    if v == "private":
        print("PRIVATE (404 to anonymous)")
        print("RESULT: PASS the repository is private")
        return 0
    print("INDETERMINATE (network error or unexpected status)")
    print("RESULT: FAIL could not determine the repository's visibility")
    return 2


if __name__ == "__main__":
    sys.exit(main())
