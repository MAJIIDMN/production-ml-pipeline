"""Latency of a running API, one request at a time over one connection.

uv run python scripts/latency.py --port 8000 --run runs/pipeline
"""

import argparse
import http.client
import json
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run", type=Path, default=Path("runs/pipeline"))
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()

    with sqlite3.connect(args.run / "store/online.db") as db:
        known = [row[0] for row in db.execute("SELECT client_id FROM online ORDER BY client_id")]
    clients = np.random.default_rng(0).choice(known, args.requests)
    connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=30)

    def call(client: int) -> float:
        body = json.dumps({"client_id": int(client)})
        started = perf_counter()
        connection.request("POST", "/predict", body, {"content-type": "application/json"})
        response = connection.getresponse()
        response.read()
        if response.status != 200:
            raise SystemExit(f"client {client}: HTTP {response.status}")
        return (perf_counter() - started) * 1000

    first = call(clients[0])
    rest = [call(c) for c in clients[1:]]
    p50, p95, p99 = np.percentile(rest, [50, 95, 99])
    print(f"first request {first:.0f} ms")
    print(f"{len(rest)} requests: p50 {p50:.1f} ms, p95 {p95:.1f} ms, p99 {p99:.1f} ms")


if __name__ == "__main__":
    main()
