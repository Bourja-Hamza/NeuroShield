import argparse
import json
import socket
import time
import uuid

from pathlib import Path
from contextlib import ExitStack
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = ROOT / "lab" / "workspace"
REPORT_DIR = ROOT / "reports" / "lab_runs"

WORKSPACE.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. FILE BURST
# ==========================================

def file_burst(duration):

    directory = WORKSPACE / f"burst_{uuid.uuid4().hex[:8]}"
    directory.mkdir()

    deadline = time.monotonic() + duration
    counter = 0

    print("[+] Starting controlled file creation")
    print("[+] Directory:", directory)

    while time.monotonic() < deadline and counter < 1000:

        for _ in range(10):

            if counter >= 1000:
                break

            counter += 1

            path = directory / f"sample_{counter}.txt"

            path.write_text(
                "NeuroShield test data\n" * 50,
                encoding="utf-8"
            )

        print(f"[FILE BURST] Created: {counter}")

        time.sleep(1)

    print("[+] Total files created:", counter)


# ==========================================
# 2. LOCAL NETWORK PROBE SIMULATION
# ==========================================

def network_scan(duration):

    host = "127.0.0.1"
    probes = 0

    print("[+] Starting local network laboratory")

    with ExitStack() as servers:

        listeners = []

        # Create our own local TCP services
        for _ in range(12):

            server = servers.enter_context(
                socket.socket(
                    socket.AF_INET,
                    socket.SOCK_STREAM
                )
            )

            server.bind((host, 0))
            server.listen(1)
            server.settimeout(2)

            listeners.append(server)

        ports = [
            server.getsockname()[1]
            for server in listeners
        ]

        print("[+] Local test ports:", ports)

        deadline = time.monotonic() + duration

        while time.monotonic() < deadline:

            with ExitStack() as connections:

                for server, port in zip(listeners, ports):

                    client = connections.enter_context(
                        socket.socket(
                            socket.AF_INET,
                            socket.SOCK_STREAM
                        )
                    )

                    client.settimeout(2)
                    client.connect((host, port))

                    peer, _ = server.accept()
                    connections.enter_context(peer)

                    peer.settimeout(2)

                    client.sendall(b"NeuroShield lab")
                    peer.recv(1024)

                    probes += 1

                print(
                    f"[NETWORK LAB] "
                    f"Total local probes: {probes}"
                )

                # Allow the collector to observe sockets
                time.sleep(2)

            time.sleep(1)

    print("[+] Network laboratory completed")


# ==========================================
# 3. COMMAND LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="NeuroShield Controlled Lab"
    )

    parser.add_argument(
        "--scenario",
        required=True,
        choices=["file_burst", "network_scan"]
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if not 1 <= args.duration <= 100:
        parser.error("Duration must be between 1 and 100 seconds")

    run_id = uuid.uuid4().hex

    report = {
        "run_id": run_id,
        "scenario": args.scenario,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed": False
    }

    try:

        if args.scenario == "file_burst":
            file_burst(args.duration)

        elif args.scenario == "network_scan":
            network_scan(args.duration)

        report["completed"] = True

    finally:

        report["ended_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

        output = REPORT_DIR / f"{run_id}.json"

        output.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8"
        )

        print("[+] Laboratory report:", output)


if __name__ == "__main__":
    main()
