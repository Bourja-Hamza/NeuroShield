
import argparse
import json
import time
import uuid

from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil

from watchdog.observers import Observer

from behavior_collector import FileMonitor
from detector import NeuroShieldDetector


ROOT = Path(__file__).resolve().parents[1]

WORKSPACE = ROOT / "lab" / "workspace"
LOG_DIR = ROOT / "logs"

WORKSPACE.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def read_counters():

    disk = psutil.disk_io_counters()
    net = psutil.net_io_counters()

    return {
        "disk_read_bps": disk.read_bytes,
        "disk_write_bps": disk.write_bytes,
        "net_sent_bps": net.bytes_sent,
        "net_recv_bps": net.bytes_recv
    }


def run_monitor(version, duration, interval):

    detector = NeuroShieldDetector(version)

    session_id = uuid.uuid4().hex

    history = deque(maxlen=120)

    handler = FileMonitor()

    observer = Observer()

    observer.schedule(
        handler,
        str(WORKSPACE),
        recursive=True
    )

    observer.start()

    psutil.cpu_percent(interval=None)

    previous = read_counters()
    previous_time = time.monotonic()

    deadline = previous_time + duration

    live_path = LOG_DIR / "live_monitor.jsonl"

    print("=== NEUROSHIELD LIVE MONITOR ===")
    print("Model:", version)
    print("Threshold:", detector.threshold)
    print("Monitoring:", WORKSPACE)

    try:

        while time.monotonic() < deadline:

            time.sleep(interval)

            current_time = time.monotonic()

            elapsed = current_time - previous_time

            counters = read_counters()

            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory().percent

            row = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "session_id": session_id,

                "interval_seconds": elapsed,

                "cpu_percent": cpu,

                "ram_percent": ram,

                "files_per_second": (
                    handler.consume() / elapsed
                ),

                "connections": sum(
                    connection.status != psutil.CONN_LISTEN

                    for connection in psutil.net_connections(
                        kind="tcp"
                    )
                )
            }

            for key in counters:

                delta = counters[key] - previous[key]

                row[key] = max(
                    0,
                    delta / elapsed
                )

            history.append(row)

            event = detector.predict_latest(
                pd.DataFrame(history)
            )

            event["model_version"] = version
            event["threshold"] = detector.threshold

            with live_path.open(
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(event, default=str) + "\n"
                )

            if event["prediction"] == 1:

                detector.log_event(event)

            print(
                f"[{event['status']}] "
                f"CPU={cpu:.1f}% | "
                f"Files/s={row['files_per_second']:.2f} | "
                f"TCP={row['connections']} | "
                f"Score={event['anomaly_score']:.4f}"
            )

            previous = counters
            previous_time = current_time

    except KeyboardInterrupt:

        print("\n[INFO] Monitoring interrupted")

    finally:

        observer.stop()
        observer.join()

        print("[+] Monitor stopped")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v2"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=300
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("Duration must be positive")

    if not 0.8 <= args.interval <= 1.5:
        parser.error("Interval must be between 0.8 and 1.5")

    run_monitor(
        args.version,
        args.duration,
        args.interval
    )


if __name__ == "__main__":
    main()
