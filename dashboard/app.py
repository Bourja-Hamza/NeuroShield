
import json
import hashlib

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroShield SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp {
    background-color: #0b1220;
}

[data-testid="stMetric"] {
    background-color: #111c2e;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #243247;
}

[data-testid="stSidebar"] {
    background-color: #080f1a;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA LOADING
# ==========================================

def read_json(path):

    if not path.exists():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_jsonl(path):

    if not path.exists():
        return pd.DataFrame()

    rows = []

    with path.open(encoding="utf-8") as file:

        for line in file:

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return pd.DataFrame(rows)


def load_benchmark():

    path = REPORTS / "final_benchmark.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def verify_model(version):

    directory = MODELS / version

    metadata = read_json(
        directory / "metadata.json"
    )

    model = directory / "isolation_forest.joblib"

    if metadata is None or not model.is_file():
        return None

    if "model_sha256" not in metadata:
        return False

    actual = hashlib.sha256(
        model.read_bytes()
    ).hexdigest()

    return actual == metadata["model_sha256"]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡️ NeuroShield")

    st.caption(
        "Behavioral Intelligence Platform"
    )

    page = st.radio(
        "Security Operations",
        [
            "Overview",
            "Live Monitoring",
            "Threat Center",
            "ML Analytics",
            "Red / Blue Lab",
            "System Integrity"
        ]
    )

    st.divider()

    st.caption("Engine: Isolation Forest")

    st.caption("Version: 2.0")

    integrity = verify_model("v2")
    if integrity is None:
        st.info("V2 model files are absent. See the training instructions in the README.")
    elif integrity:
        st.success("Model integrity verified")
    else:
        st.error("Model integrity check failed")

    if st.button("Refresh data"):
        st.rerun()


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.title("Security Operations Overview")

    st.caption(
        "AI-powered behavioral anomaly detection"
    )

    benchmark = load_benchmark()

    if benchmark.empty:

        st.warning("Benchmark not found")

    else:

        selected = benchmark[
            (benchmark["model"] == "v2")
            & (benchmark["dataset"] == "test")
        ]

        if not selected.empty:

            metrics = selected.iloc[0]

            a, b, c, d = st.columns(4)

            a.metric(
                "Accuracy",
                f"{metrics['accuracy']:.2%}"
            )

            b.metric(
                "Precision",
                f"{metrics['precision']:.2%}"
            )

            c.metric(
                "Recall",
                f"{metrics['recall']:.2%}"
            )

            d.metric(
                "False Positive Rate",
                f"{metrics['fpr']:.2%}"
            )

        test = benchmark[
            benchmark["dataset"] == "test"
        ]

        chart = test.melt(
            id_vars="model",
            value_vars=[
                "accuracy",
                "precision",
                "recall",
                "f1"
            ],
            var_name="metric",
            value_name="score"
        )

        fig = px.bar(
            chart,
            x="metric",
            y="score",
            color="model",
            barmode="group",
            template="plotly_dark",
            title="Independent Test Benchmark"
        )

        fig.update_yaxes(
            tickformat=".0%",
            range=[0, 1.05]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            test,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# LIVE MONITORING
# ==========================================

elif page == "Live Monitoring":

    st.title("Live Behavioral Monitoring")

    st.caption(
        "Latest observations from the monitoring engine"
    )

    auto_refresh = st.toggle(
        "Auto refresh",
        value=True
    )

    @st.fragment(
        run_every=2 if auto_refresh else None
    )
    def live_panel():

        df = read_jsonl(
            LOGS / "live_monitor.jsonl"
        )

        if df.empty:

            st.info(
                "Start src/live_monitor.py "
                "to receive system observations."
            )

            return

        # Display the latest monitoring session

        session = df["session_id"].iloc[-1]

        df = df[
            df["session_id"] == session
        ].tail(300).copy()

        df["timestamp"] = pd.to_datetime(
            df["timestamp"]
        )

        latest = df.iloc[-1]

        a, b, c, d = st.columns(4)

        a.metric(
            "CPU",
            f"{latest['cpu_percent']:.1f}%"
        )

        b.metric(
            "RAM",
            f"{latest['ram_percent']:.1f}%"
        )

        c.metric(
            "TCP Sockets",
            int(latest["connections"])
        )

        d.metric(
            "Files/s",
            f"{latest['files_per_second']:.2f}"
        )

        age = (
            pd.Timestamp.now(tz="UTC")
            - latest["timestamp"]
        ).total_seconds()

        if age > 5:
            st.warning(
                f"Last sample received {age:.0f}s ago"
            )

        elif latest["prediction"] == 1:
            st.error("Anomalous behavior detected")

        else:
            st.success("Normal behavioral profile")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["anomaly_score"],
                name="Anomaly Score",
                mode="lines"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["threshold"],
                name="Threshold",
                mode="lines",
                line=dict(
                    color="red",
                    dash="dash"
                )
            )
        )

        fig.update_layout(
            template="plotly_dark",
            title="Anomaly Score Timeline",
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            fig_cpu = px.line(
                df,
                x="timestamp",
                y=[
                    "cpu_percent",
                    "ram_percent"
                ],
                template="plotly_dark",
                title="System Resources"
            )

            st.plotly_chart(
                fig_cpu,
                use_container_width=True
            )

        with right:

            fig_tcp = px.line(
                df,
                x="timestamp",
                y="connections",
                template="plotly_dark",
                title="TCP Activity"
            )

            st.plotly_chart(
                fig_tcp,
                use_container_width=True
            )

        st.dataframe(
            df.tail(15).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    live_panel()


# ==========================================
# THREAT CENTER
# ==========================================

elif page == "Threat Center":

    st.title("Anomaly Investigation Center")

    alerts = read_jsonl(
        LOGS / "security_events.jsonl"
    )

    if alerts.empty:

        st.info("No anomaly events recorded")

    else:

        a, b = st.columns(2)

        a.metric(
            "Recorded alerts",
            len(alerts)
        )

        b.metric(
            "Maximum anomaly score",
            round(
                alerts["anomaly_score"].max(),
                4
            )
        )

        min_score = st.slider(
            "Minimum anomaly score",
            0.0,
            1.0,
            0.0
        )

        filtered = alerts[
            alerts["anomaly_score"] >= min_score
        ]

        st.dataframe(
            filtered.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export alerts CSV",
            filtered.to_csv(index=False),
            file_name="neuroshield_alerts.csv",
            mime="text/csv"
        )

        st.caption(
            "Alerts represent detected anomalies, "
            "not confirmed cyberattacks."
        )


# ==========================================
# ML ANALYTICS
# ==========================================

elif page == "ML Analytics":

    st.title("Machine Learning Analytics")

    col1, col2 = st.columns(2)

    with col1:

        version = st.selectbox(
            "Model",
            ["v2", "v1"]
        )

    with col2:

        split = st.selectbox(
            "Dataset",
            ["test", "validation"]
        )

    directory = (
        REPORTS / version / split
    )

    report = read_json(
        directory / "metrics.json"
    )

    if report:

        metrics = report["metrics"]

        a, b, c, d = st.columns(4)

        a.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        b.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        c.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        d.metric(
            "F1-score",
            f"{metrics['f1']:.2%}"
        )

    charts = [
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall.png",
        "score_distribution.png"
    ]

    columns = st.columns(2)

    for index, name in enumerate(charts):

        path = directory / name

        if path.exists():

            with columns[index % 2]:

                st.image(
                    str(path),
                    use_container_width=True
                )

    scenario_path = (
        directory / "scenario_analysis.csv"
    )

    if scenario_path.exists():

        st.subheader("Scenario Analysis")

        st.dataframe(
            pd.read_csv(scenario_path),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# RED / BLUE LAB
# ==========================================

elif page == "Red / Blue Lab":

    st.title("Adversarial Robustness Laboratory")

    st.subheader("V1 vs V2")

    benchmark = load_benchmark()

    if not benchmark.empty:

        st.dataframe(
            benchmark,
            use_container_width=True,
            hide_index=True
        )

    path = REPORTS / "robustness_comparison.csv"
    aggregate_path = REPORTS / "v1" / "robustness_lab" / "robustness_summary.csv"

    if path.exists():

        df = pd.read_csv(path)

        fig = px.bar(
            df,
            x="profile",
            y="recall",
            color="version",
            barmode="group",
            template="plotly_dark",
            title="Controlled Robustness Experiments"
        )

        fig.update_yaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            df,
            use_container_width=True
        )

    elif aggregate_path.is_file():
        summary = pd.read_csv(aggregate_path)
        st.caption("Published V1 robustness results by workload profile")
        st.plotly_chart(
            px.bar(summary, x="profile", y="mean_recall").update_yaxes(tickformat=".0%"),
            width="stretch"
        )
        st.dataframe(summary, width="stretch")
    else:

        st.info(
            "Run src/compare_robustness.py "
            "to generate the comparison."
        )

    optimization = (
        REPORTS / "v2"
        / "optimization_results.csv"
    )

    if optimization.exists():

        st.subheader("Hyperparameter Optimization")

        df = pd.read_csv(optimization)

        st.dataframe(
            df.sort_values(
                "f1",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# SYSTEM INTEGRITY
# ==========================================

elif page == "System Integrity":

    st.title("Model Integrity & Configuration")

    for version in ["v1", "v2"]:

        st.subheader(version.upper())

        integrity = verify_model(version)
        if integrity is None:
            st.info("Local model or metadata is missing. Follow the training instructions in the README.")
        elif integrity:

            st.success(
                "SHA-256 verification successful"
            )

        else:

            st.error(
                "Integrity verification failed"
            )

        metadata = read_json(
            MODELS / version / "metadata.json"
        )

        if metadata:

            st.json(metadata, expanded=False)


st.divider()

st.caption(
    "NeuroShield — Academic Behavioral "
    "Anomaly Detection Laboratory"
)
