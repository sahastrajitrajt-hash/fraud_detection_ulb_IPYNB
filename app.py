"""
Fraud monitoring app — Intelligent Financial Fraud Detection System (ULB dataset)

Run:   streamlit run app.py
Needs: fraud_model.pkl (and optionally sample_transactions.csv) created by the
notebook, placed next to this file or inside an outputs/ folder.
"""
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud monitor", page_icon="🛡️", layout="wide")


def find(filename):
    for path in (filename, os.path.join("outputs", filename)):
        if os.path.exists(path):
            return path
    return None


@st.cache_resource
def load_bundle():
    path = find("fraud_model.pkl")
    return joblib.load(path) if path else None


@st.cache_data
def load_sample():
    path = find("sample_transactions.csv")
    return pd.read_csv(path) if path else None


bundle = load_bundle()
if bundle is None:
    st.error("Model file not found. Run the notebook first, then place "
             "fraud_model.pkl next to app.py.")
    st.stop()

model, FEATURES = bundle["model"], bundle["features"]

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
threshold = st.sidebar.slider(
    "Alert threshold", 0.01, 0.99, float(round(bundle.get("threshold", 0.5), 2)), 0.01,
    help="A transaction is flagged when its fraud probability is at or above this "
         "value. Lower it to catch more fraud, at the cost of more false alarms.")
st.sidebar.caption(f"Model: **{bundle.get('name', 'trained model')}**  \n"
                   f"Tuned threshold: {bundle.get('threshold', 0.5):.2f}")
metrics = bundle.get("test_metrics")
if metrics:
    st.sidebar.subheader("Test-set performance")
    for k in ("Precision", "Recall", "F1-score", "PR-AUC"):
        if k in metrics:
            st.sidebar.write(f"{k}: **{metrics[k]:.3f}**")

# ---------------- Header ----------------
st.title("Credit card fraud monitor")
st.write("Score card transactions with the trained model and review the ones "
         "flagged as likely fraud.")

tab_file, tab_one = st.tabs(["Check a batch of transactions", "Test one transaction"])


def score(df):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"The file is missing these columns: {', '.join(missing)}. "
                 "It needs Time, V1–V28 and Amount, like creditcard.csv.")
        st.stop()
    out = df.copy()
    out["Fraud probability"] = model.predict_proba(df[FEATURES])[:, 1]
    out["Flagged"] = out["Fraud probability"] >= threshold
    return out


# ---------------- Tab 1: batch ----------------
with tab_file:
    uploaded = st.file_uploader("Upload a CSV of transactions (same columns as creditcard.csv)",
                                type="csv")
    sample = load_sample()
    data = None
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    elif sample is not None and st.checkbox("Use the demo file (test-set transactions)", value=True):
        data = sample

    if data is None:
        st.info("Upload a CSV to start, or put sample_transactions.csv next to app.py "
                "to use the demo file.")
    else:
        result = score(data)
        flagged = result[result["Flagged"]].sort_values("Fraud probability", ascending=False)

        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions checked", f"{len(result):,}")
        c2.metric("Flagged as fraud", f"{len(flagged):,}")
        c3.metric("Flag rate", f"{len(flagged) / len(result) * 100:.2f}%")

        if "Class" in result.columns:
            actual = result["Class"] == 1
            caught = int((actual & result["Flagged"]).sum())
            missed = int((actual & ~result["Flagged"]).sum())
            false_alarms = int((~actual & result["Flagged"]).sum())
            d1, d2, d3 = st.columns(3)
            d1.metric("Real frauds caught", f"{caught} of {int(actual.sum())}")
            d2.metric("Frauds missed", missed)
            d3.metric("False alarms", false_alarms)

        st.subheader("Flagged transactions, highest risk first")
        show_cols = ["Fraud probability", "Amount", "Time"] + \
                    (["Class"] if "Class" in result.columns else [])
        st.dataframe(flagged[show_cols].style.format({"Fraud probability": "{:.4f}",
                                                      "Amount": "{:.2f}"}),
                     width="stretch", height=320)

        st.subheader("How risk scores are spread")
        counts, edges = np.histogram(result["Fraud probability"], bins=20, range=(0, 1))
        hist = pd.DataFrame({"Transactions": counts},
                            index=[f"{edges[i]:.2f}" for i in range(20)])
        st.bar_chart(hist)
        st.caption("Most transactions sit near 0. The flagged ones sit at or above the threshold.")

        st.download_button("Download flagged transactions",
                           flagged.to_csv(index=False).encode("utf-8"),
                           file_name="flagged_transactions.csv", mime="text/csv")

# ---------------- Tab 2: one transaction ----------------
with tab_one:
    sample = load_sample()
    if sample is None:
        st.info("Put sample_transactions.csv next to app.py to test single transactions.")
    else:
        st.write("Pick a real transaction from the test data and see what the model decides.")
        b1, b2 = st.columns(2)
        if b1.button("Random genuine transaction"):
            st.session_state["row"] = sample[sample["Class"] == 0].sample(1).index[0]
        if b2.button("Random fraud transaction"):
            st.session_state["row"] = sample[sample["Class"] == 1].sample(1).index[0]

        if "row" in st.session_state:
            row = sample.loc[[st.session_state["row"]]]
            prob = float(model.predict_proba(row[FEATURES])[0, 1])
            actual = "Fraud" if int(row["Class"].iloc[0]) == 1 else "Genuine"
            predicted = "Fraud" if prob >= threshold else "Genuine"

            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud probability", f"{prob * 100:.2f}%")
            m2.metric("Model says", predicted)
            m3.metric("Actually was", actual)
            st.progress(min(max(prob, 0.0), 1.0))

            if predicted == actual:
                st.success("The model got this one right.")
            elif actual == "Fraud":
                st.error("Missed fraud: the model scored this below the threshold.")
            else:
                st.warning("False alarm: a genuine transaction was flagged.")

            st.write(f"Amount: **{row['Amount'].iloc[0]:.2f}**  ·  "
                     f"Time: **{int(row['Time'].iloc[0]):,} s** after the first transaction")
            with st.expander("All 30 input values"):
                st.dataframe(row[FEATURES].T.rename(columns={row.index[0]: "value"}))
