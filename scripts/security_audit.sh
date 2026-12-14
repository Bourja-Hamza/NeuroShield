#!/usr/bin/env bash

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

source venv/bin/activate || exit 1

umask 077

mkdir -p reports/security

echo "========================================"
echo "     NEUROSHIELD SECURITY AUDIT"
echo "========================================"

date -u > reports/security/audit_date.txt

# 1. Static Application Security Testing

echo ""
echo "[1/4] Running Bandit..."

bandit -r src dashboard lab \
    -f json \
    -o reports/security/bandit_report.json

BANDIT_STATUS=$?

# 2. Software Composition Analysis

echo ""
echo "[2/4] Running pip-audit..."

python -m pip_audit \
    -f json \
    -o reports/security/dependency_audit.json

DEPENDENCY_STATUS=$?

# 3. Integrity verification

echo ""
echo "[3/4] Checking file integrity..."

MANIFEST="reports/final_experiment.sha256"
TEST_SELECTION=()
if [[ ! -f "$MANIFEST" ]]; then
    MANIFEST="reports/local_models.sha256"
    TEST_SELECTION=(-m 'not benchmark')
fi
if [[ -f "$MANIFEST" ]]; then
    sha256sum -c "$MANIFEST" > reports/security/integrity_report.txt 2>&1
    INTEGRITY_STATUS=$?
else
    echo "Train both models and run scripts/create_model_manifest.sh." > reports/security/integrity_report.txt
    INTEGRITY_STATUS=1
    TEST_SELECTION=(-m 'not integration and not benchmark')
fi

cat reports/security/integrity_report.txt

# 4. Software tests

echo ""
echo "[4/4] Running software tests..."

python -m pytest tests/ -q "${TEST_SELECTION[@]}" \
    --junitxml=reports/security/software_tests.xml

TEST_STATUS=$?

# Final summary

{
    echo "=== NEUROSHIELD SECURITY SUMMARY ==="
    echo "Bandit exit code: $BANDIT_STATUS"
    echo "Dependency audit exit code: $DEPENDENCY_STATUS"
    echo "Integrity exit code: $INTEGRITY_STATUS"
    echo "Pytest exit code: $TEST_STATUS"
} | tee reports/security/audit_summary.txt

if (( BANDIT_STATUS != 0 ||
      DEPENDENCY_STATUS != 0 ||
      INTEGRITY_STATUS != 0 ||
      TEST_STATUS != 0 )); then

    echo "[WARNING] Audit findings or execution errors require review"
    exit 1
fi

echo "[OK] All audit commands completed successfully"
