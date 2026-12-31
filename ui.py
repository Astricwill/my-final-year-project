import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Configure the Streamlit page title and layout.
st.set_page_config(
    page_title="Student Lifestyle Predictor",
    layout="wide",
)

# Determine the base directory of this script so paths work reliably.
BASE_DIR = Path(__file__).resolve().parent

# Try to load the cleaned dataset from either the data folder or the project root.
DATA_PATHS = [
    BASE_DIR / "data" / "Cleaned_dataset.csv",
    BASE_DIR / "Cleaned_dataset.csv",
]

# Path to the saved machine learning model file.
MODEL_PATH = BASE_DIR / "model" / "rf_model.pkl"

# Label mapping used to convert numeric model outputs into readable lifestyle categories.
LIFESTYLE_LABELS = {
    0: "Unhealthy",
    1: "Moderately Healthy",
    2: "Healthy",
}

# The input values for each survey feature shown in the UI.
CATEGORY_OPTIONS = {
    "Age": ["16 - 18", "19 -21", "22 -24"],
    "Gender": ["Female", "Male"],
    "Level": ["100 Level", "200 Level", "300 Level", "400 Level", "500 Level"],
    "Faculty": [
        "College of Medical Sciences",
        "Computing and Applied Sciences",
        "Engineering",
        "Law",
        "Management and Social Sciences",
    ],
    "SleepHours": ["4-5 hours", "6-7 hours", "Less than 4 hours", "More than 7 hours"],
    "Rested": ["Always", "Rarely", "Sometimes"],
    "StudyHours": ["1-2 hours", "3-4 hours", "Less than 1 hour", "More than 4 hours"],
    "ScreenTime": ["2-4 hours", "5-7 hours", "Less than 2 hours", "more than 7 hours"],
    "ExerciseFreq": ["1-2 times", "3-4time", "5 or more times", "Never"],
    "ExerciseDuration": ["20-40 minutes", "40-60 minutes", "Less then 20 minutes", "More than 60 minutes"],
    "DietQuality": ["Fairly healthy", "Unhealthy", "Very healthy", "Very unhealthy"],
    "MealSkipping": ["Always", "Never", "Often", "Sometimes"],
    "StressFrequency": ["Always", "Never", "Often", "Sometimes"],
    "StressManagement": ["Fairly well", "Poorly", "Very poorly", "Very well"],
}

# Create numeric encodings for each categorical option so the trained model can use them.
ENCODING_MAPS = {
    key: {option: idx for idx, option in enumerate(options)}
    for key, options in CATEGORY_OPTIONS.items()
}

# The order in which features must appear when constructing the model input dataframe.
FEATURE_ORDER = [
    "Age",
    "Gender",
    "Level",
    "Faculty",
    "SleepHours",
    "Rested",
    "StudyHours",
    "ScreenTime",
    "ExerciseFreq",
    "ExerciseDuration",
    "DietQuality",
    "MealSkipping",
    "StressFrequency",
    "StressManagement",
]

@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the cleaned dataset from disk and cache the result."""
    for path in DATA_PATHS:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("Cleaned_dataset.csv not found in project root or data folder.")

@st.cache_resource
def load_model():
    """Load the pre-trained Random Forest model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found at model/rf_model.pkl. Run preprocessing and save the model first.")
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_lifestyle_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return a count of each lifestyle category for charting."""
    return (
        df["Lifestyle"]
        .value_counts()
        .rename(index=LIFESTYLE_LABELS)
        .rename_axis("Lifestyle")
        .reset_index(name="Count")
    )

@st.cache_data
def get_summary_metrics(df: pd.DataFrame) -> dict:
    """Compute summary metrics shown in the overview tab."""
    return {
        "Total Responses": len(df),
        "Healthy Students": int((df["Lifestyle"] == 2).sum()),
        "Moderately Healthy": int((df["Lifestyle"] == 1).sum()),
        "Unhealthy": int((df["Lifestyle"] == 0).sum()),
        "Average Score": float(df["score"].mean()),
    }


def encode_inputs(inputs: dict) -> pd.DataFrame:
    """Convert user selections into the numeric input format expected by the model."""
    encoded = {key: ENCODING_MAPS[key][value] for key, value in inputs.items()}
    return pd.DataFrame([encoded], columns=FEATURE_ORDER)


def predict_lifestyle(model, input_df: pd.DataFrame) -> tuple[int, float, dict]:
    """Run the model prediction and return the predicted label, confidence, and probabilities."""
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    proba_by_label = {LIFESTYLE_LABELS[i]: float(probabilities[i]) for i in range(len(probabilities))}
    confidence = float(probabilities[prediction])
    return prediction, confidence, proba_by_label


def main():
    """Build the Streamlit UI and connect user inputs to data, charts, and predictions."""
    st.markdown(
        """
        <style>
        .dashboard-hero {
            padding: 1.8rem 2rem;
            margin: 0.25rem 0 1.5rem;
            border: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
            border-left: 5px solid var(--primary-color);
            border-radius: 1rem;
            background: linear-gradient(
                120deg,
                var(--secondary-background-color),
                var(--background-color)
            );
        }
        .dashboard-hero .eyebrow {
            margin: 0 0 0.4rem;
            color: var(--primary-color);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .dashboard-hero h1 {
            margin: 0;
            color: var(--text-color);
            font-size: clamp(1.8rem, 4vw, 2.7rem);
            line-height: 1.15;
        }
        .dashboard-hero p {
            max-width: 48rem;
            margin: 0.7rem 0 0;
            color: var(--text-color);
            opacity: 0.82;
            font-size: 1rem;
        }
        div[data-testid="stMetric"] {
            height: 100%;
            padding: 1rem 1.1rem;
            border: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
            border-radius: 0.85rem;
            background: var(--secondary-background-color);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--text-color);
            opacity: 0.78;
        }
        div[data-testid="stTabs"] button {
            color: var(--text-color);
            font-weight: 600;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: var(--primary-color);
        }
        div[data-testid="stTabs"] button:hover {
            color: var(--primary-color);
        }
        div[data-testid="stFormSubmitButton"] button {
            min-height: 2.8rem;
            border-radius: 0.65rem;
            font-weight: 700;
        }
        @media (max-width: 640px) {
            .dashboard-hero {
                padding: 1.3rem 1.1rem;
            }
        }
        </style>
        <section class="dashboard-hero">
            <div class="eyebrow">Student wellbeing · Data dashboard</div>
            <h1>Student lifestyle insights</h1>
            <p>Explore the student dataset, compare lifestyle patterns, and estimate a category from survey responses.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # Load data and model once and reuse them across the app.
    df = load_data()
    model = load_model()

    # Create three main app tabs for overview, data exploration, and prediction.
    overview, explorer, predictor = st.tabs(["Overview", "Explore Data", "Predict Lifestyle"])

    with overview:
        st.subheader("At a glance")
        metrics = get_summary_metrics(df)

        # Display high-level dataset metrics in theme-aware cards.
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Responses", metrics["Total Responses"])
        col2.metric("Healthy", metrics["Healthy Students"])
        col3.metric("Moderately Healthy", metrics["Moderately Healthy"])
        col4.metric("Unhealthy", metrics["Unhealthy"])
        col5.metric("Average Score", f'{metrics["Average Score"]:.1f}')

        st.markdown("### Lifestyle distribution")
        dist = get_lifestyle_distribution(df)
        st.bar_chart(data=dist.set_index("Lifestyle"))

        with st.expander("About the data and model"):
            st.write(
                "This dashboard uses the cleaned student lifestyle dataset and a "
                "pre-trained Random Forest model. The lifestyle labels are based on "
                "the project's scoring rules."
            )
            st.caption(
                "Dashboard colors follow the active Streamlit theme for readable "
                "text and contrast in light and dark modes."
            )
            stats = df[FEATURE_ORDER + ["score", "Lifestyle"]].describe().T
            st.dataframe(
                stats.style.format({"mean": "{:.2f}", "std": "{:.2f}"}),
                use_container_width=True,
            )

    with explorer:
        st.subheader("Explore student responses")
        st.write("Adjust the filters to compare groups, then choose a feature to inspect.")
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        fac_filter = filter_col1.multiselect(
            "Faculty",
            CATEGORY_OPTIONS["Faculty"],
            default=CATEGORY_OPTIONS["Faculty"],
        )
        age_filter = filter_col2.multiselect(
            "Age group",
            CATEGORY_OPTIONS["Age"],
            default=CATEGORY_OPTIONS["Age"],
        )
        lifestyle_filter = filter_col3.multiselect(
            "Lifestyle category",
            list(LIFESTYLE_LABELS.values()),
            default=list(LIFESTYLE_LABELS.values()),
        )

        # Convert selected text values into encoded values for filtering against the stored dataset.
        fac_values = [ENCODING_MAPS["Faculty"][x] for x in fac_filter] if fac_filter else list(ENCODING_MAPS["Faculty"].values())
        age_values = [ENCODING_MAPS["Age"][x] for x in age_filter] if age_filter else list(ENCODING_MAPS["Age"].values())
        lifestyle_values = [
            value for value, label in LIFESTYLE_LABELS.items()
            if label in lifestyle_filter
        ]
        filtered = df[
            df["Faculty"].isin(fac_values)
            & df["Age"].isin(age_values)
            & df["Lifestyle"].isin(lifestyle_values)
        ]

        st.caption(f"Showing {len(filtered):,} of {len(df):,} responses")

        st.markdown("### Compare a feature")
        chart_col, chart_area = st.columns([1, 2])
        chart_feature = chart_col.selectbox(
            "Feature to visualize",
            [
                "SleepHours",
                "Rested",
                "StudyHours",
                "ScreenTime",
                "ExerciseFreq",
                "ExerciseDuration",
                "DietQuality",
                "MealSkipping",
                "StressFrequency",
                "StressManagement",
            ],
            index=0,
        )

        # Generate a bar chart for the selected feature using the filtered dataset.
        feature_counts = filtered[chart_feature].value_counts().sort_index()
        if chart_feature in CATEGORY_OPTIONS:
            reverse_map = {v: k for k, v in ENCODING_MAPS[chart_feature].items()}
            feature_counts.index = feature_counts.index.map(reverse_map)
        chart_area.bar_chart(feature_counts)

        with st.expander("View filtered responses"):
            st.dataframe(filtered.head(100), use_container_width=True)

    with predictor:
        st.subheader("Try a lifestyle prediction")
        st.write(
            "Choose the survey responses that best match the student. "
            "The model will estimate a lifestyle category."
        )

        with st.form(key="lifestyle_form"):
            cols = st.columns(2, gap="large")
            inputs = {}

            # Build a selectbox for each model feature so users can choose survey values.
            for idx, feature in enumerate(FEATURE_ORDER):
                target_col = cols[idx % 2]
                inputs[feature] = target_col.selectbox(feature, CATEGORY_OPTIONS[feature])
            submit = st.form_submit_button("Estimate lifestyle", type="primary", use_container_width=True)

        if submit:
            input_df = encode_inputs(inputs)
            prediction, confidence, probabilities = predict_lifestyle(model, input_df)
            st.success(
                f"Estimated category: {LIFESTYLE_LABELS[prediction]} · "
                f"{confidence:.1%} model confidence"
            )

            prob_df = pd.DataFrame.from_dict(probabilities, orient="index", columns=["Probability"]).rename_axis("Lifestyle").reset_index()
            result_col, probability_col = st.columns([1, 2])
            result_col.metric("Most likely category", LIFESTYLE_LABELS[prediction])
            result_col.metric("Model confidence", f"{confidence:.1%}")
            probability_col.markdown("#### Category probabilities")
            probability_col.bar_chart(prob_df.set_index("Lifestyle"))
            with st.expander("View encoded model input"):
                st.dataframe(input_df, use_container_width=True)

    st.sidebar.markdown("## About this dashboard")
    st.sidebar.write(
        "Explore lifestyle patterns in the cleaned Topfaith University student dataset "
        "or try the Random Forest lifestyle classifier."
    )
    st.sidebar.caption("Use the tabs to switch between overview, exploration, and prediction.")
    st.sidebar.code("streamlit run ui.py", language="bash")


if __name__ == "__main__":
    main()
