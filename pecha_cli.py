#!/usr/bin/env python3
"""
Pencha (পেঁচা) - Simple CLI OSINT Tool Template for Kali Linux.
"""

import argparse
from datetime import datetime, timezone
import json
import socket
import sys
import urllib.error
import urllib.request

BANNER = r"""
  ========================================================================
      ------

      
      [ TOOL ] :: পেঁচা v1.0          [ PLATFORM ] :: Kali Linux CLI
      [ MODULE ] :: Passive OSINT     [ MODE ] :: Stealth Recon
  ========================================================================
"""


def _dns_host(target: str) -> str:
    """Strip scheme/path/port so host:port or URL targets resolve correctly."""
    host = target.strip()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0]
    if host.startswith("[") and "]" in host:  # IPv6 literal
        return host[1:].split("]", 1)[0]
    return host.split(":", 1)[0]


def resolve_dns(target: str) -> list[str]:
    """Resolve IPv4/IPv6 addresses for a domain or host."""
    addresses: list[str] = []
    try:
        infos = socket.getaddrinfo(_dns_host(target), None)
        for info in infos:
            addr = info[4][0]
            if addr not in addresses:
                addresses.append(addr)
    except socket.gaierror as exc:
        print(f"[!] DNS resolution failed for {target}: {exc}", file=sys.stderr)
    return addresses


def fetch_headers(url: str, timeout: int = 8) -> dict[str, str]:
    """Fetch HTTP response headers passively using a standard User-Agent."""
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Pencha-OSINT/1.0 (+https://example.local)"},
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {
                "final_url": resp.geturl(),
                "status": str(resp.status),
                "headers": dict(resp.headers.items()),
            }
    except urllib.error.HTTPError as exc:
        return {
            "final_url": url,
            "status": str(exc.code),
            "headers": dict(exc.headers.items()) if exc.headers else {},
        }
    except Exception as exc:
        print(f"[!] HTTP header lookup failed for {url}: {exc}", file=sys.stderr)
        return {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pecha_cli",
        description="Pencha (পেঁচা) - Lightweight CLI OSINT template for Kali Linux.",
    )
    parser.add_argument(
        "-t",
        "--target",
        required=True,
        help="Target domain or host (e.g., example.com)",
    )
    parser.add_argument(
        "--dns",
        action="store_true",
        help="Run DNS A/AAAA address lookup",
    )
    parser.add_argument(
        "--headers",
        action="store_true",
        help="Fetch HTTP/HTTPS response headers",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all enabled passive checks",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional path to save JSON results",
    )
    parser.add_argument(
        "--no-banner",
        action="store_true",
        help="Suppress ASCII banner output",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.no_banner:
        print(BANNER)

    run_dns = args.dns or args.all or (not args.dns and not args.headers)
    run_headers = args.headers or args.all

    report = {
        "tool": "pencha",
        "target": args.target,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "findings": {},
    }

    print(f"[*] Target locked: {args.target}")

    if run_dns:
        print("[*] Running DNS resolution...")
        ips = resolve_dns(args.target)
        report["findings"]["dns"] = ips
        print(f"[+] Resolved IPs: {', '.join(ips) if ips else 'None'}")

    if run_headers:
        print("[*] Fetching HTTP headers...")
        header_data = fetch_headers(args.target)
        report["findings"]["http"] = header_data
        if header_data:
            print(f"[+] HTTP Status: {header_data.get('status')} ({header_data.get('final_url')})")
            for key, val in header_data.get("headers", {}).items():
                print(f"    {key}: {val}")

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
            print(f"[+] Saved report to {args.output}")
        except OSError as exc:
            print(f"[!] Failed to write output file {args.output}: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
