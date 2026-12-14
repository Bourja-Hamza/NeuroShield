#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
umask 077

artifacts=(
    models/v1/isolation_forest.joblib
    models/v1/metadata.json
    models/v2/isolation_forest.joblib
    models/v2/metadata.json
)

for artifact in "${artifacts[@]}"; do
    if [[ ! -f "$artifact" ]]; then
        printf 'Missing %s. Train both models as described in the README.\n' "$artifact" >&2
        exit 1
    fi
done

mkdir -p reports
temporary_manifest=$(mktemp reports/.local_models.sha256.XXXXXX)
trap 'rm -f -- "$temporary_manifest"' EXIT
sha256sum -- "${artifacts[@]}" > "$temporary_manifest"
mv -- "$temporary_manifest" reports/local_models.sha256
printf '%s\n' 'Wrote reports/local_models.sha256.'
