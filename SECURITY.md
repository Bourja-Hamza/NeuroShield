# Security policy

NeuroShield is an academic Linux behavioral anomaly detection prototype. Treat detections as signals for human review. Host-level metrics and a limited experimental dataset can lead to false positives and missed activity. The prototype provides no automatic containment.

## Authorized laboratory use

Run telemetry collection and workload simulations on Linux systems you own or have explicit permission to monitor. Use synthetic files under the laboratory workspace and the simulator's own loopback TCP services. Keep collected telemetry, local logs, datasets, and individual experiment records private.

## Model safety

Joblib uses Python pickle for model serialization. Loading a malicious artifact can execute code under the account that starts NeuroShield. Load locally trained artifacts or artifacts from a trusted, authenticated release channel. Store the model and its metadata in a directory that only the operator can write. Run the monitor and dashboard under an unprivileged account and bind the dashboard to loopback.

SHA-256 detects changes relative to a trusted reference. A party able to replace a model can also replace an adjacent checksum. Keep reference manifests independently protected, verify provenance before deserialization, and use cryptographic signatures if models are distributed.

## Responsible disclosure

Use **Security → Advisories → Report a vulnerability** on GitHub when private vulnerability reporting is available. If the control is unavailable, use a GitHub issue to request a private contact channel without publishing technical details. Include the affected version or commit, impact, and a minimal description when communicating privately. Remove secrets, host identifiers, and private telemetry from attachments. Coordinate public disclosure with the maintainer.

[GitHub private reporting instructions](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)
