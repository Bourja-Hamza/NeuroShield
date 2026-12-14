#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")"

ROOT="$(pwd)"

PYTHON="$ROOT/venv/bin/python"
DASHBOARD_PORT="${STREAMLIT_SERVER_PORT:-8501}"

MONITOR_PID=""
DASHBOARD_PID=""

umask 077

# ==========================================
# Clean shutdown
# ==========================================

cleanup() {

    trap - EXIT INT TERM

    echo ""
    echo "[INFO] Stopping NeuroShield..."

    for pid in "$MONITOR_PID" "$DASHBOARD_PID"; do

        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
        fi

    done

    for pid in "$MONITOR_PID" "$DASHBOARD_PID"; do

        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null || true
        fi

    done

    echo "[OK] NeuroShield stopped"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=========================================="
echo "           NEUROSHIELD V2.0"
echo "     Behavioral Intelligence Platform"
echo "=========================================="

# ==========================================
# 1. Check Python environment
# ==========================================

echo ""
echo "[1/5] Checking Python environment..."

if [[ ! -x "$PYTHON" ]]; then

    echo "[ERROR] Virtual environment not found. Run scripts/setup.sh." >&2
    exit 1

fi

"$PYTHON" --version

# ==========================================
# 2. Verify dependencies
# ==========================================

echo ""
echo "[2/5] Checking dependencies..."

"$PYTHON" -c "
import psutil
import watchdog
import pandas
import numpy
import sklearn
import joblib
import streamlit
import plotly
import matplotlib
print('[OK] Dependencies available')
"

# ==========================================
# 3. Verify integrity
# ==========================================

echo ""
echo "[3/5] Verifying model integrity..."

MANIFEST="reports/final_experiment.sha256"
if [[ ! -f "$MANIFEST" ]]; then
    MANIFEST="reports/local_models.sha256"
fi
if [[ ! -f "$MANIFEST" ]]; then
    echo "[ERROR] Train both models, then run scripts/create_model_manifest.sh." >&2
    exit 1
fi
sha256sum -c "$MANIFEST"

# ==========================================
# 4. Start monitoring engine
# ==========================================

echo ""
echo "[4/5] Starting Detection Engine..."

mkdir -p logs

"$PYTHON" -u src/live_monitor.py \
    --version v2 \
    --duration 86400 \
    --interval 1 \
    > logs/monitor_runtime.log 2>&1 &

MONITOR_PID=$!

sleep 2

if ! kill -0 "$MONITOR_PID" 2>/dev/null; then

    echo "[ERROR] Monitoring engine failed"
    cat logs/monitor_runtime.log
    exit 1

fi

echo "[OK] Detection Engine started"

# ==========================================
# 5. Start SOC dashboard
# ==========================================

echo ""
echo "[5/5] Starting SOC Dashboard..."

"$PYTHON" -m streamlit run dashboard/app.py \
    --server.address 127.0.0.1 \
    --server.port "$DASHBOARD_PORT" \
    --server.headless true \
    > logs/dashboard_runtime.log 2>&1 &

DASHBOARD_PID=$!

sleep 3

if ! kill -0 "$DASHBOARD_PID" 2>/dev/null; then

    echo "[ERROR] Dashboard failed"
    cat logs/dashboard_runtime.log
    exit 1

fi

echo ""
echo "=========================================="
echo "       NEUROSHIELD PROCESSES STARTED"
echo "=========================================="
echo ""
echo "Dashboard : http://127.0.0.1:$DASHBOARD_PORT"
echo "Model     : Isolation Forest V2"
echo "Monitor   : PID $MONITOR_PID"
echo "Dashboard : PID $DASHBOARD_PID"
echo ""
echo "Press CTRL+C to stop NeuroShield"
echo ""

# Open browser if available

if [[ -t 1 && -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null 2>&1; then

    xdg-open "http://127.0.0.1:$DASHBOARD_PORT" \
        >/dev/null 2>&1 &

fi

# Stop everything if either engine exits

wait -n "$MONITOR_PID" "$DASHBOARD_PID"
