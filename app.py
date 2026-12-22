from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from src.data.preprocess_data import (
    CATEGORICAL_FEATURES,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


# ==================================================
# Page Configuration
# ==================================================

st.set_page_config(
    page_title="Student Early Warning System",
    page_icon="🎓",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "artifacts" / "final_model.joblib"


# ==================================================
# Custom Design
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #172b4d;
}

[data-testid="stSidebar"] {
    background-color: #172b4d;
}

[data-testid="stSidebar"] * {
    color: white;
}

h1, h2, h3 {
    color: #172b4d;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce4ef;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# Load Model and Results
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(RESULTS / "final_test_metrics.json") as file:
        return json.load(file)


if not MODEL_PATH.exists():
    st.error("The trained model file was not found.")
    st.stop()

if not (RESULTS / "final_test_metrics.json").exists():
    st.error("The model evaluation results were not found.")
    st.stop()

bundle = load_model()
model = bundle["model"]
threshold = bundle["threshold"]
feature_names = bundle["feature_names"]

metrics = load_metrics()


# ==================================================
# Categorical Options
# ==================================================

encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["categorical"]
    .named_steps["encoder"]
)

category_options = dict(zip(
    CATEGORICAL_FEATURES,
    encoder.categories_
))

binary_features = [
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "International"
]

category_labels = {
    feature: {0: "No", 1: "Yes"}
    for feature in binary_features
}

category_labels.update({
    "Gender": {
        0: "Female",
        1: "Male"
    },
    "Daytime/evening attendance": {
        0: "Evening",
        1: "Daytime"
    },
    "Marital status": {
        1: "Single",
        2: "Married",
        3: "Widowed",
        4: "Divorced",
        5: "Facto union",
        6: "Legally separated"
    }
})

# Human-readable categorical labels based on UCI metadata

category_labels.update({

    "Application mode": {
        1: "General admission - Phase 1",
        2: "Ordinance 612/93",
        5: "Azores special admission",
        7: "Other higher education qualification",
        10: "Ordinance 854-B/99",
        15: "International admission",
        16: "Madeira special admission",
        17: "General admission - Phase 2",
        18: "General admission - Phase 3",
        26: "Different study plan",
        27: "Other institution",
        39: "Admission for students over 23",
        42: "Transfer",
        43: "Change of course",
        44: "Technology specialization diploma",
        51: "Change of institution or course",
        53: "Short-cycle diploma",
        57: "International institution/course change"
    },

    "Course": {
        33: "Biofuel Technology",
        171: "Animation and Multimedia",
        8014: "Social Service - Evening",
        9003: "Agronomy",
        9070: "Communication Design",
        9085: "Veterinary Nursing",
        9119: "Computer Engineering",
        9130: "Equine Studies",
        9147: "Management",
        9238: "Social Service",
        9254: "Tourism",
        9500: "Nursing",
        9556: "Oral Hygiene",
        9670: "Advertising and Marketing",
        9773: "Journalism and Communication",
        9853: "Basic Education",
        9991: "Management - Evening"
    },

    "Previous qualification": {
        1: "Secondary Education",
        2: "Bachelor's Degree",
        3: "Higher Education Degree",
        4: "Master's Degree",
        5: "Doctorate",
        6: "Higher Education Attendance",
        9: "Incomplete Grade 12",
        10: "Incomplete Grade 11",
        12: "Other Grade 11 Education",
        14: "Grade 10",
        15: "Incomplete Grade 10",
        19: "Basic Education - Third Cycle",
        38: "Basic Education - Second Cycle",
        39: "Technology Specialization",
        40: "First-Cycle Degree",
        42: "Higher Technical Education",
        43: "Second-Cycle Master's"
    },

    "Nacionality": {
        1: "Portuguese",
        2: "German",
        6: "Spanish",
        11: "Italian",
        13: "Dutch",
        14: "English",
        17: "Lithuanian",
        21: "Angolan",
        22: "Cape Verdean",
        24: "Guinean",
        25: "Mozambican",
        26: "Santomean",
        32: "Turkish",
        41: "Brazilian",
        62: "Romanian",
        100: "Moldovan",
        101: "Mexican",
        103: "Ukrainian",
        105: "Russian",
        108: "Cuban",
        109: "Colombian"
    }

})
# Parent education labels

parent_qualification_labels = {
    1: "Secondary Education",
    2: "Bachelor's Degree",
    3: "Higher Education Degree",
    4: "Master's Degree",
    5: "Doctorate",
    6: "Higher Education Attendance",
    9: "Incomplete Grade 12",
    10: "Incomplete Grade 11",
    11: "Grade 7 (Old System)",
    12: "Other Grade 11 Education",
    13: "Complementary High School - Year 2",
    14: "Grade 10",
    18: "Commerce Education",
    19: "Basic Education - Third Cycle",
    20: "Complementary High School",
    22: "Technical and Vocational Education",
    25: "Incomplete Complementary High School",
    26: "Grade 7",
    27: "General High School - Second Cycle",
    29: "Incomplete Grade 9",
    30: "Grade 8",
    31: "Administration and Commerce",
    33: "Accounting and Administration",
    34: "Unknown",
    35: "Unable to Read or Write",
    36: "Basic Literacy",
    37: "Basic Education - First Cycle",
    38: "Basic Education - Second Cycle",
    39: "Technology Specialization",
    40: "First-Cycle Degree",
    41: "Specialized Higher Studies",
    42: "Higher Technical Education",
    43: "Second-Cycle Master's",
    44: "Third-Cycle Doctorate"
}

category_labels.update({
    "Mother's qualification": parent_qualification_labels,
    "Father's qualification": parent_qualification_labels
})

# Load occupation labels from local JSON file

import json
from pathlib import Path

occupation_path = (
    Path(__file__).resolve().parent
    / "occupation_labels.json"
)

with occupation_path.open("r", encoding="utf-8") as file:
    occupation_labels = json.load(file)

for feature, labels in occupation_labels.items():
    category_labels[feature] = {
        int(code): label
        for code, label in labels.items()
    }

def format_category(feature, value):
    labels = category_labels.get(feature, {})
    return labels.get(value, f"Code {value}")


def categorical_input(feature):
    return st.selectbox(
        feature,
        options=list(category_options[feature]),
        index=None,
        placeholder="Select a value",
        format_func=lambda value: format_category(
            feature, value
        ),
        key=feature
    )


def numerical_input(feature):

    if feature in [
        "Admission grade",
        "Previous qualification (grade)"
    ]:
        return st.number_input(
            feature,
            min_value=0.0,
            max_value=200.0,
            value=None,
            step=0.1,
            key=feature
        )

    if feature == "Curricular units 1st sem (grade)":
        return st.number_input(
            feature,
            min_value=0.0,
            max_value=20.0,
            value=None,
            step=0.1,
            key=feature
        )

    if feature in [
        "Unemployment rate",
        "Inflation rate",
        "GDP"
    ]:
        return st.number_input(
            feature,
            value=None,
            step=0.1,
            key=feature
        )

    return st.number_input(
        feature,
        min_value=0,
        value=None,
        step=1,
        key=feature
    )


# ==================================================
# Sidebar
# ==================================================

with st.sidebar:

    st.title("🎓 Student EWS")

    st.caption("Academic Decision Support System")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Student Risk Prediction",
            "Model Performance"
        ]
    )

    st.divider()

    st.write("**Model:** Logistic Regression")
    st.write(f"**Threshold:** {threshold:.2f}")
    st.write("**Prediction stage:** After first semester")

    st.divider()

    st.caption(
        "Machine Learning Semester Project"
    )


# ==================================================
# Dashboard
# ==================================================

if page == "Dashboard":

    st.title("Student Early Warning System")

    st.markdown(
        "### Early Student Dropout Prediction"
    )

    st.write(
        "A machine learning-based decision support "
        "system designed to help academic advisors "
        "identify students who may require additional "
        "academic support."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Records",
        f"{metrics['Training Samples'] + metrics['Testing Samples']:,}"
    )

    c2.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c3.metric(
        "Dropout Recall",
        f"{metrics['Recall']:.2%}"
    )

    c4.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC']:.2%}"
    )

    st.subheader("How the System Works")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 1. Enter Data")
        st.write(
            "Provide student background and "
            "first-semester academic information."
        )

    with c2:
        st.markdown("### 2. Analyze Risk")
        st.write(
            "The trained machine learning model "
            "calculates a dropout risk score."
        )

    with c3:
        st.markdown("### 3. Support Students")
        st.write(
            "Academic advisors review the prediction "
            "and determine appropriate support."
        )

    st.divider()

    st.subheader("Project Information")

    st.write("**Dataset:** UCI Student Dropout Dataset")
    st.write("**Selected model:** Logistic Regression")
    st.write("**Input features:** 30")
    st.write("**Classification:** Binary Classification")

    st.info(
        "This system is an academic prototype. "
        "It supports human decisions and should not "
        "be used to penalize or exclude students."
    )


# ==================================================
# Student Risk Prediction
# ==================================================

elif page == "Student Risk Prediction":

    st.title("Student Risk Prediction")

    st.write(
        "Enter information for a student who has "
        "completed the first semester."
    )

    st.caption(
        "Categorical codes follow the original UCI "
        "dataset encoding. Consult the dataset "
        "documentation for code definitions."
    )

    st.link_button(
        "View UCI Dataset Documentation",
        "https://archive.ics.uci.edu/dataset/697/"
        "predict+students+dropout+and+academic+success"
    )

    with st.form("prediction_form"):

        inputs = {}

        st.subheader("1. Personal and Background Information")

        columns = st.columns(3)

        for i, feature in enumerate(
            CATEGORICAL_FEATURES
        ):
            with columns[i % 3]:
                inputs[feature] = categorical_input(
                    feature
                )

        st.divider()

        st.subheader("2. Enrollment Information")

        columns = st.columns(3)

        for i, feature in enumerate(
            NUMERICAL_ENROLLMENT_FEATURES
        ):
            with columns[i % 3]:
                inputs[feature] = numerical_input(
                    feature
                )

        st.divider()

        st.subheader("3. First-Semester Performance")

        columns = st.columns(3)

        for i, feature in enumerate(
            NUMERICAL_FIRST_SEMESTER_FEATURES
        ):
            with columns[i % 3]:
                inputs[feature] = numerical_input(
                    feature
                )

        submitted = st.form_submit_button(
            "Analyze Student Risk"
        )

    if submitted:

        missing = [
            name for name in feature_names
            if inputs.get(name) is None
        ]

        if missing:

            st.warning(
                "Please complete all required fields."
            )

            st.write("Missing fields:", ", ".join(missing))

        elif (
            inputs["Curricular units 1st sem (approved)"]
            > inputs["Curricular units 1st sem (enrolled)"]
        ):

            st.error(
                "Approved units cannot exceed "
                "enrolled units."
            )

        else:

            student = pd.DataFrame(
                [inputs],
                columns=feature_names
            )

            positive_index = list(
                model.classes_
            ).index(bundle["positive_class"])

            score = float(
                model.predict_proba(student)[
                    0, positive_index
                ]
            )

            prediction = int(score >= threshold)

            st.divider()

            st.subheader("Prediction Results")

            c1, c2 = st.columns(2)

            c1.metric(
                "Dropout Risk Score",
                f"{score:.3f}"
            )

            c2.metric(
                "Decision Threshold",
                f"{threshold:.2f}"
            )

            st.progress(score)

            if prediction == 1:

                st.warning(
                    "Elevated Dropout Risk — "
                    "Advisor Review Recommended"
                )

                st.subheader("Recommended Actions")

                st.markdown("""
- Arrange an academic advising meeting.
- Review academic performance.
- Discuss possible financial or personal barriers.
- Offer appropriate academic support.
- Monitor the student's progress.
""")

            else:

                st.success(
                    "Below the Dropout Risk Threshold"
                )

                st.subheader("Recommended Actions")

                st.markdown("""
- Continue regular academic monitoring.
- Encourage student engagement.
- Maintain access to academic support.
- Reassess when new information becomes available.
""")

            st.info(
                "The risk score is an uncalibrated "
                "model estimate, not a confirmed "
                "probability of future dropout. "
                "Human review is required."
            )


# ==================================================
# Model Performance
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results for the selected "
        "Logistic Regression model."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "F1-score",
        f"{metrics['F1']:.2%}"
    )

    c5.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC']:.2%}"
    )

    c6.metric(
        "Average Precision",
        f"{metrics['Average Precision']:.2%}"
    )

    st.divider()

    st.subheader("Classification Outcomes")

    outcomes = pd.DataFrame({
        "Outcome": [
            "True Negatives",
            "False Positives",
            "False Negatives",
            "True Positives"
        ],
        "Students": [
            metrics["TN"],
            metrics["FP"],
            metrics["FN"],
            metrics["TP"]
        ]
    })

    st.dataframe(
        outcomes,
        hide_index=True,
        use_container_width=True
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Confusion Matrix",
        "ROC Curve",
        "Precision-Recall",
        "Robustness"
    ])

    with tab1:
        path = RESULTS / "final_confusion_matrix.png"
        if path.exists():
            st.image(str(path))
        else:
            st.warning("Chart unavailable.")

    with tab2:
        path = RESULTS / "final_roc_curve.png"
        if path.exists():
            st.image(str(path))
        else:
            st.warning("Chart unavailable.")

    with tab3:
        path = RESULTS / "final_precision_recall_curve.png"
        if path.exists():
            st.image(str(path))
        else:
            st.warning("Chart unavailable.")

    with tab4:
        path = RESULTS / "logistic_robustness_analysis.png"
        if path.exists():
            st.image(str(path))
        else:
            st.warning("Chart unavailable.")

    st.subheader("Model Limitations")

    st.markdown("""
- Results are specific to the evaluated dataset.
- Some dropout cases remain undetected.
- False alerts may increase advisor workload.
- Enrolled students are grouped with graduates.
- Risk scores have not been calibrated.
- External validation is required before deployment.
- Fairness across student groups has not been established.
- The test partition was accessed during earlier development. The evaluation protocol was subsequently corrected, but independent external validation is still required.
""")


# ==================================================
# Footer
# ==================================================

st.divider()

st.caption(
    "Student Early Warning System | "
    "Machine Learning Decision Support | "
    "Academic Prototype"
)