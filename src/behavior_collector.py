import argparse
import csv
import math
import time
import uuid
import threading
import logging

from pathlib import Path
from datetime import datetime, timezone

import psutil

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"
WATCH_DIR = ROOT / "lab" / "workspace"

FEATURES = [
    "cpu_percent",
    "ram_percent",
    "disk_read_bps",
    "disk_write_bps",
    "files_per_second",
    "connections",
    "net_sent_bps",
    "net_recv_bps"
]

COLUMNS = [
    "timestamp",
    "session_id",
    "scenario",
    "interval_seconds",
    *FEATURES,
    "label"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


# ==========================================
# 2. File Creation Monitor
# ==========================================

class FileMonitor(FileSystemEventHandler):

    def __init__(self):
        super().__init__()
        self.created_files = 0
        self.lock = threading.Lock()

    def on_created(self, event):

        if not event.is_directory:

            with self.lock:
                self.created_files += 1

    def consume(self):

        with self.lock:

            count = self.created_files
            self.created_files = 0

        return count


# ==========================================
# 3. System Counters
# ==========================================

def read_counters():

    disk = psutil.disk_io_counters()
    network = psutil.net_io_counters()

    if disk is None or network is None:
        raise RuntimeError(
            "System counters unavailable"
        )

    return {
        "disk_read": disk.read_bytes,
        "disk_write": disk.write_bytes,
        "net_sent": network.bytes_sent,
        "net_recv": network.bytes_recv
    }


def calculate_rate(current, previous, elapsed):

    if elapsed <= 0:
        raise ValueError("Invalid sample interval")

    if current < previous:
        raise ValueError("System counter decreased")

    return (current - previous) / elapsed


# ==========================================
# 4. Network Monitoring
# ==========================================

def count_connections():

    connections = psutil.net_connections(
        kind="tcp"
    )

    return sum(
        connection.status != psutil.CONN_LISTEN
        for connection in connections
    )


# ==========================================
# 5. Input Validation
# ==========================================

def validate_metrics(metrics):

    for feature in FEATURES:

        value = metrics[feature]

        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite metric: {feature}"
            )

        if value < 0:
            raise ValueError(
                f"Negative metric: {feature}"
            )

    for feature in [
        "cpu_percent",
        "ram_percent"
    ]:

        if metrics[feature] > 100:
            raise ValueError(
                f"Invalid percentage: {feature}"
            )


# ==========================================
# 6. Behavior Collector
# ==========================================

def collect(duration, interval, scenario, label):

    DATA_DIR.mkdir(
        parents=True, exist_ok=True
    )

    WATCH_DIR.mkdir(
        parents=True, exist_ok=True
    )

    session_id = uuid.uuid4().hex

    output = DATA_DIR / (
        f"session_{session_id}.csv"
    )

    monitor = FileMonitor()

    observer = Observer()

    observer.schedule(
        monitor,
        str(WATCH_DIR),
        recursive=True
    )

    observer.start()

    samples = 0

    logging.info(
        "Starting NeuroShield collector"
    )

    logging.info(
        "Scenario: %s | Label: %s",
        scenario, label
    )

    logging.info(
        "Monitoring directory: %s",
        WATCH_DIR
    )

    logging.info(
        "Output: %s", output
    )

    try:

        # Initialize CPU and system counters
        psutil.cpu_percent(interval=None)

        previous = read_counters()

        monitor.consume()

        start = time.monotonic()
        previous_time = start
        deadline = start + duration

        with output.open(
            "x",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=COLUMNS
            )

            writer.writeheader()

            while time.monotonic() < deadline:

                remaining = (
                    deadline - time.monotonic()
                )

                if remaining <= 0:
                    break

                time.sleep(
                    min(interval, remaining)
                )

                current = read_counters()

                now = time.monotonic()

                elapsed = now - previous_time

                cpu = psutil.cpu_percent(
                    interval=None
                )

                files = monitor.consume()

                metrics = {
                    "cpu_percent": cpu,

                    "ram_percent":
                        psutil.virtual_memory().percent,

                    "disk_read_bps": calculate_rate(
                        current["disk_read"],
                        previous["disk_read"],
                        elapsed
                    ),

                    "disk_write_bps": calculate_rate(
                        current["disk_write"],
                        previous["disk_write"],
                        elapsed
                    ),

                    "files_per_second":
                        files / elapsed,

                    "connections":
                        count_connections(),

                    "net_sent_bps": calculate_rate(
                        current["net_sent"],
                        previous["net_sent"],
                        elapsed
                    ),

                    "net_recv_bps": calculate_rate(
                        current["net_recv"],
                        previous["net_recv"],
                        elapsed
                    )
                }

                validate_metrics(metrics)

                row = {
                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),

                    "session_id": session_id,
                    "scenario": scenario,

                    "interval_seconds":
                        round(elapsed, 4),

                    **{
                        key: round(value, 4)
                        for key, value
                        in metrics.items()
                    },

                    "label": label
                }

                writer.writerow(row)
                file.flush()

                samples += 1

                logging.info(
                    "CPU=%5.1f%% | "
                    "RAM=%5.1f%% | "
                    "Files/s=%6.2f | "
                    "TCP=%3d | "
                    "Write=%8.2f KB/s",
                    metrics["cpu_percent"],
                    metrics["ram_percent"],
                    metrics["files_per_second"],
                    metrics["connections"],
                    metrics["disk_write_bps"] / 1024
                )

                previous = current
                previous_time = now

    except KeyboardInterrupt:

        logging.info(
            "Collection stopped by user"
        )

    finally:

        observer.stop()
        observer.join()

        logging.info(
            "Collection completed"
        )

        logging.info(
            "Samples collected: %d",
            samples
        )

        logging.info(
            "Dataset: %s", output
        )


# ==========================================
# 7. Command Line Interface
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="NeuroShield Behavior Collector"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=60
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "idle",
            "browsing",
            "development",
            "file_activity",
            "lab_suspicious",
            "file_burst",
            "network_scan"
            ],
        required=True
    )

    args = parser.parse_args()

    if not 1 <= args.duration <= 3600:
        parser.error(
            "Duration must be between 1 and 3600"
        )

    if not 0.2 <= args.interval <= 60:
        parser.error(
            "Interval must be between 0.2 and 60"
        )

    label = int(args.scenario in {
        "lab_suspicious",
        "file_burst",
        "network_scan"
    })

    collect(
        duration=args.duration,
        interval=args.interval,
        scenario=args.scenario,
        label=label
    )


if __name__ == "__main__":
    main()
