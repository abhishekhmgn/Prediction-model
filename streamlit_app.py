"""
Simple Streamlit dashboard for the School Attendance AI/ML project.

Run this command from the project folder:
    streamlit run streamlit_app.py

This app loads the trained model and lets a user test attendance-risk predictions
through a simple web interface.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "attendance_model.joblib"
RISK_REPORT_PATH = BASE_DIR / "reports" / "risk_predictions.csv"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
CLUSTER_PATH = BASE_DIR / "reports" / "cluster_summary.csv"

st.set_page_config(
    page_title="School Attendance Risk Prediction",
    page_icon="🏫",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    risk_report = pd.read_csv(RISK_REPORT_PATH)
    cluster_summary = pd.read_csv(CLUSTER_PATH)
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return risk_report, cluster_summary, metrics


def get_recommendation(probability: float) -> str:
    if probability >= 0.75:
        return "High Priority Support"
    if probability >= 0.50:
        return "Monitor"
    return "Normal Monitoring"


model = load_model()
risk_report, cluster_summary, metrics = load_reports()

st.title("🏫 School Attendance Risk Prediction System")
st.write(
    "This app demonstrates the deployed machine learning model. "
    "It predicts whether a district/student group may need attendance support."
)

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
summary_col1.metric("Model Accuracy", f"{metrics['accuracy']:.1%}")
summary_col2.metric("ROC-AUC", f"{metrics['roc_auc']:.1%}")
summary_col3.metric("Total Records", f"{len(risk_report):,}")
summary_col4.metric(
    "High Priority Records",
    f"{(risk_report['recommendation'] == 'High Priority Support').sum():,}",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Make Prediction", "Risk Report", "Model Performance", "Attendance Clusters"]
)

with tab1:
    st.subheader("Test the Attendance Risk Model")
    st.write(
        "Enter attendance information below. The model will return a risk probability "
        "and a support recommendation."
    )

    left, right = st.columns([1, 1])

    with left:
        sample_choice = st.selectbox(
            "Optional: load a sample record from the risk report",
            options=["Manual entry"] + risk_report.head(25).index.astype(str).tolist(),
        )

        if sample_choice != "Manual entry":
            sample = risk_report.loc[int(sample_choice)]
            default_district = str(sample["district_name"])
            default_category = str(sample["category"])
            default_group = str(sample["student_group"])
            # These fields are not all stored in the final report, so keep reasonable defaults.
            default_student_count_2020 = 100
            default_rate_2020 = float(sample["attendance_rate_2021"])
            default_student_count_2019 = 100
            default_rate_2019 = min(100.0, float(sample["attendance_rate_2021"]) + 2)
        else:
            default_district = "Example District"
            default_category = "Homelessness"
            default_group = "Students Experiencing Homelessness"
            default_student_count_2020 = 100
            default_rate_2020 = 82.5
            default_student_count_2019 = 120
            default_rate_2019 = 88.4

        district_name = st.text_input("District name", value=default_district)
        category = st.text_input("Category", value=default_category)
        student_group = st.text_input("Student group", value=default_group)
        attendance_cluster = st.selectbox("Attendance cluster", options=[0, 1, 2], index=1)

    with right:
        student_count_2020 = st.number_input(
            "2020-2021 student count",
            min_value=0,
            value=int(default_student_count_2020),
            step=1,
        )
        attendance_rate_2020 = st.slider(
            "2020-2021 attendance rate",
            min_value=0.0,
            max_value=100.0,
            value=float(default_rate_2020),
            step=0.1,
        )
        student_count_2019 = st.number_input(
            "2019-2020 student count",
            min_value=0,
            value=int(default_student_count_2019),
            step=1,
        )
        attendance_rate_2019 = st.slider(
            "2019-2020 attendance rate",
            min_value=0.0,
            max_value=100.0,
            value=float(default_rate_2019),
            step=0.1,
        )

    if st.button("Predict Attendance Risk", type="primary"):
        input_row = pd.DataFrame(
            [
                {
                    "district_name": district_name,
                    "category": category,
                    "student_group": student_group,
                    "student_count_2020": student_count_2020,
                    "attendance_rate_2020": attendance_rate_2020,
                    "student_count_2019": student_count_2019,
                    "attendance_rate_2019": attendance_rate_2019,
                    "attendance_cluster": attendance_cluster,
                }
            ]
        )

        probability = float(model.predict_proba(input_row)[0][1])
        prediction = int(model.predict(input_row)[0])
        recommendation = get_recommendation(probability)

        result_col1, result_col2, result_col3 = st.columns(3)
        result_col1.metric("Prediction", "Support Needed" if prediction == 1 else "Normal Monitoring")
        result_col2.metric("Risk Probability", f"{probability:.1%}")
        result_col3.metric("Recommendation", recommendation)

        if recommendation == "High Priority Support":
            st.warning(
                "The model recommends high-priority attendance support for this group. "
                "A school administrator should review the case before taking action."
            )
        elif recommendation == "Monitor":
            st.info("The model recommends monitoring this group for attendance concerns.")
        else:
            st.success("The model recommends normal monitoring for this group.")

with tab2:
    st.subheader("School Board Risk Report")
    st.write(
        "This table shows the model's risk predictions for the records in the dataset. "
        "The highest-risk records are shown first."
    )

    recommendation_filter = st.multiselect(
        "Filter by recommendation",
        options=sorted(risk_report["recommendation"].unique()),
        default=sorted(risk_report["recommendation"].unique()),
    )
    filtered_report = risk_report[risk_report["recommendation"].isin(recommendation_filter)]

    st.dataframe(filtered_report, use_container_width=True)

    csv_data = filtered_report.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered risk report as CSV",
        data=csv_data,
        file_name="attendance_risk_report.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Model Performance")
    st.write(
        "These metrics show how well the model performed on the test data. "
        "Recall is important because the school board does not want to miss groups that may need support."
    )

    performance_col1, performance_col2 = st.columns(2)

    with performance_col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.1%}")

    with performance_col2:
        confusion = pd.DataFrame(
            metrics["confusion_matrix"],
            columns=["Predicted Normal", "Predicted Support"],
            index=["Actual Normal", "Actual Support"],
        )
        st.write("Confusion Matrix")
        st.dataframe(confusion, use_container_width=True)

    st.write("Classification Report")
    report_df = pd.DataFrame(metrics["classification_report"]).transpose()
    st.dataframe(report_df, use_container_width=True)

with tab4:
    st.subheader("Attendance Pattern Clusters")
    st.write(
        "The project uses KMeans clustering to categorize records into attendance-pattern groups. "
        "This helps satisfy the categorization requirement and gives the school board a summary of attendance patterns."
    )

    st.dataframe(cluster_summary, use_container_width=True)

    chart_data = cluster_summary.set_index("attendance_cluster")[
        ["attendance_rate_2019", "attendance_rate_2020", "attendance_rate_2021"]
    ]
    st.bar_chart(chart_data)
