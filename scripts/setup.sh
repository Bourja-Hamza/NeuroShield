#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."

case "${1:-}" in
    "") requirements=requirements.txt ;;
    --dev) requirements=requirements-dev.txt ;;
    --locked) requirements=requirements-lock.txt ;;
    -h|--help)
        printf '%s\n' 'Usage: scripts/setup.sh [--dev|--locked]'
        exit 0
        ;;
    *)
        printf '%s\n' 'Usage: scripts/setup.sh [--dev|--locked]' >&2
        exit 2
        ;;
esac

if (( $# > 1 )); then
    printf '%s\n' 'Choose one dependency mode.' >&2
    exit 2
fi

umask 077
mkdir -p data/{raw,processed,robustness} models/{v1,v2} logs lab/workspace reports
if [[ ! -e venv && ! -L venv ]]; then
    "${NEUROSHIELD_PYTHON:-python3}" -m venv venv
fi
if [[ ! -f venv/pyvenv.cfg || ! -x venv/bin/python ]]; then
    printf '%s\n' 'venv exists but is incomplete. Repair or move it before running setup again.' >&2
    exit 1
fi
if [[ "$requirements" != requirements-lock.txt ]]; then
    venv/bin/python -m pip install 'pip>=26.3.1'
fi
venv/bin/python -m pip install -r "$requirements"
printf '%s\n' 'Environment ready. Activate it with: source venv/bin/activate'
