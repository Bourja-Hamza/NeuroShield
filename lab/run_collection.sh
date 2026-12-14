#!/usr/bin/env bash

set -e

cd "$(dirname "$0")/.."

if [[ ! -x venv/bin/python ]]; then
    echo "[ERROR] Run scripts/setup.sh to prepare venv." >&2
    exit 1
fi
source venv/bin/activate

run_session() {

    local scenario="$1"

    echo ""
    echo "=================================="
    echo "NeuroShield - $scenario"
    echo "=================================="

    python src/behavior_collector.py \
        --duration 120 \
        --interval 1 \
        --scenario "$scenario" &

    collector_pid=$!

    sleep 5

    if ! kill -0 "$collector_pid" 2>/dev/null; then
        echo "[ERROR] Collector failed to start"
        return 1
    fi

    if ! python lab/red_team/behavior_simulator.py \
        --scenario "$scenario" \
        --duration 100; then

        kill "$collector_pid" 2>/dev/null || true
        wait "$collector_pid" 2>/dev/null || true

        echo "[ERROR] Simulation failed"
        return 1
    fi

    wait "$collector_pid"

    echo "[OK] Session completed"

    sleep 5
}

# File Burst : 3 sessions

for i in 1 2 3; do
    echo "File Burst - Session $i/3"
    run_session file_burst
done

# Loopback TCP workload: 3 distinct sessions for the dataset split.

for i in 1 2 3; do
    echo "Loopback TCP workload - Session $i/3"
    run_session network_scan
done

echo ""
echo "[+] Collection completed"

python src/dataset_audit.py
