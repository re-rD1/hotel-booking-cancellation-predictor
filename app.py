import streamlit as st
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
import plotly.graph_objects as go
import pickle


# ======================================================
# PAGE CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="Hotel Booking Demand",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ======================================================
# LOAD SUPPORTING DATA
# ======================================================

BASE_DIR = Path(__file__).resolve().parent

@st.cache_data
def load_country_data():
    return pd.read_csv(
        BASE_DIR / "countries_continents.csv"
    )

df_country = load_country_data()

list_country = sorted(df_country["Country"].unique())

country_mapping = df_country.set_index(
    "Country"
)["Continent"].to_dict()

df_holiday = pd.read_csv(
    BASE_DIR / "national_holiday_Portugal2027.csv"
)
df_holiday["date"] = pd.to_datetime(
    df_holiday["date"],
    format="%m/%d/%Y"
)

holiday_dates = set(df_holiday["date"].dt.date)

# ==================================================
# LOAD MACHINE LEARNING MODEL
# ==================================================

@st.cache_resource
def load_model():

    with open(
        BASE_DIR / "model_xgboost_hotel_final.sav",
        "rb"
    ) as file:

        model_data = pickle.load(file)

    return model_data


model_data = load_model()
model = model_data
threshold = float(model.threshold)

# ======================================================
# CUSTOM STYLE
# ======================================================

st.markdown("""
<style>

    .dashboard-header {
        background-color: #142B45;
        padding: 28px 32px;
        border-radius: 8px;
        margin-bottom: 24px;
    }

    .header-label {
        color: #B0E0E6;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 16px;
    }

    .header-title {
        color: #FFFFFF;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .header-subtitle {
        color: #CBD5E1;
        font-size: 16px;
    }

    /*INFORMATION CARDS*/

    .st-key-hotel_card,
    .st-key-guest_card,
    .st-key-booking_card,
    .st-key-history_card,
    .st-key-result_card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 16px;
    }

     /* SECTION TITLES */

    .st-key-hotel_card h3,
    .st-key-guest_card h3,
    .st-key-booking_card h3,
    .st-key-history_card h3 {
        color: #142B45;
        font-size: 22px;
        font-weight: 700;
        text-align: left;
        line-height: 1.4;
        margin-top: 0px;
        margin-bottom: 12px;
        padding-top: 0px;
        padding-bottom: 0px;
    }

    /* CARD HEIGHT ALIGNMENT */

    .st-key-hotel_card,
    .st-key-guest_card {
        min-height: 480px;
    }

    .st-key-booking_card,
    .st-key-history_card {
        min-height: 385px;
    }

    /* PROBABILITY SCORECARD */

    .probability-card {
        text-align: center;
        padding: 12px 0 0 0;
    }

    .probability-label {
        color: #64748B;
        font-size: 18px;
        font-weight: 500;
        margin-bottom: 8px;
    }

    .probability-value {
        color: #142B45;
        font-size: 76px;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0px;
    }

    .probability-threshold {
        color: #64748B;
        font-size: 14px;
        text-align: center;
        margin-top: 8px;
    }

    /* RISK LEVEL INDICATOR */

    .risk-badge-wrapper {
        display: flex;
        justify-content: center;
    }

    .risk-badge {
        display: inline-block;
        padding: 12px 24px;
        border-radius: 30px;
        font-size: 16px;
        font-weight: 600;
        text-align: center;
    }

    .risk-low {
        background-color: #E1F3E9;
        color: #237C46;
    }

    .risk-high {
        background-color: #F9E5E5;
        color: #B83C3C;
    }

    /* GAUGE CHART STYLING */

    .gauge-title {
        color: #142B45;
        font-size: 22px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 8px;
    }

    .gauge-legend {
        display: flex;
        justify-content: center;
        gap: 28px;
        margin-top: 4px;
    }

    .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14px;
        color: #64748B;
    }

    .legend-color {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 3px;
    }

    .gauge-caption {
        text-align: center;
        color: #64748B;
        font-size: 14px;
        margin-top: 8px;
    }

</style>
""", unsafe_allow_html=True)

# ======================================================
# HEADER
# ======================================================

st.html("""
<div class="dashboard-header">
    <div class="header-label">
        MACHINE LEARNING APPLICATION
    </div>
    <div class="header-title">
        HOTEL BOOKING DEMAND
    </div>
    <div class="header-subtitle">
        Predictive Analytics | Reservation Cancellation Predictor
    </div>
</div>
""")

st.write(
    "Enter reservation details to assess "
    "the likelihood of cancellation."
)


# ======================================================
# HOTEL & STAY INFORMATION
# ======================================================

row1_left, row1_right = st.columns(2, gap="medium")

with row1_left, st.container(border=True, key="hotel_card"):


    st.subheader("Hotel & Stay Information")

    hotel = st.radio(
        "Hotel Type",
        options=["City Hotel", "Resort Hotel"],
        horizontal=True
    )

    booking_date = date.today()
    col1, col2 = st.columns(2)

    with col1:
        arrival_date = st.date_input(
            "Check-in Date",
            value=booking_date,
            min_value=booking_date,
            max_value=min(
                booking_date + timedelta(days=737),
                date(2027, 12, 30))
        )

    with col2:
        departure_date = st.date_input(
            "Check-out Date",
            value=arrival_date + timedelta(days=3),
            min_value=arrival_date + timedelta(days=1),
            max_value=arrival_date + timedelta(days=32)
        )

    # Automatic Feature Engineering

    lead_time = (arrival_date - booking_date).days
    total_nights = (departure_date - arrival_date).days

    weekend_nights = sum(
        (arrival_date + timedelta(days=i)).weekday() in [5, 6]
        for i in range(total_nights)
    )

    weekday_nights = total_nights - weekend_nights

    is_holiday_day = int(
        arrival_date in holiday_dates
        or
        (arrival_date + timedelta(days=1)) in holiday_dates
    )

    with col1:
        stays_in_weekend_nights = st.number_input(
        "Weekend Nights",
        value=weekend_nights,
        disabled=True
        )

        if hotel == "City Hotel":
            room_options = [
                "A", "B", "C", "D", "E", "F", "G"
            ]
        else:
            room_options = [
                "A", "B", "C", "D", "E",
                "F", "G", "H", "L"
            ]

        rsv_room = st.selectbox(
            "Reserved Room Type",
            options=room_options
        )

    with col2:

        stays_in_week_nights = st.number_input(
            "Weekday Nights",
            value=weekday_nights,
            disabled=True
        )

        meal_labels = {
            "BB": "BB - Bed & Breakfast",
            "FB": "FB - Full Board",
            "HB": "HB - Half Board",
            "SC": "SC - Self Catering"
        }

        meal = st.selectbox(
            "Meal Type",
            options=["BB", "FB", "HB", "SC"],
            format_func=lambda x: meal_labels[x]
        )

    holiday_status = "Yes" if is_holiday_day == 1 else "No"

    st.caption(
        f"Lead Time: {lead_time} Days | "
        f"Total Stay Duration: {total_nights} Nights | "
        f"Holiday Period: {holiday_status}"
    )


# ======================================================
# GUEST INFORMATION
# ======================================================

with row1_right, st.container(border=True, key="guest_card"):

    st.subheader("Guest Information")

    col1, col2 = st.columns(2)

    with col1:

        country = st.selectbox(
            "Country of Origin",
            options=list_country,
            index=list_country.index("Portugal")
        )

        adults = st.number_input(
            "Adults",
            min_value=1,
            max_value=4,
            value=2,
            step=1
        )

        babies = st.number_input(
            "Babies",
            min_value=0,
            max_value=2,
            value=0,
            step=1
        )

    with col2:

        continent = country_mapping[country]
        is_domestic = int(country == "Portugal")

        st.text_input(
            "Continent",
            value=continent,
            disabled=True
        )

        children = st.number_input(
            "Children",
            min_value=0,
            max_value=3,
            value=0,
            step=1
        )

        is_rpt_guest = st.radio(
            "Repeat Guest",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            horizontal=True
        )

    total_guests = adults + children + babies

    guest_origin = (
        "Domestic" if is_domestic == 1
        else "International"
    )

    st.caption(
        f"Total Guests: {total_guests} | "
        f"Guest Origin: {guest_origin}"
    )


# ======================================================
# BOOKING INFORMATION
# ======================================================

row2_left, row2_right = st.columns(2, gap="medium")

with row2_left, st.container(border=True, key="booking_card"):

    st.subheader("Booking Information")

    col1, col2 = st.columns(2)

    with col1:

        market_seg = st.selectbox(
            "Market Segment",
            options=[
                "Direct",
                "Corporate",
                "Online TA",
                "Offline TA/TO",
                "Groups"
            ],
            index=2
        )

        dep_type = st.selectbox(
            "Deposit Type",
            options=[
                "No Deposit",
                "Refundable",
                "Non Refund"
            ]
        )

    with col2:

        dist_channel = st.selectbox(
            "Distribution Channel",
            options=[
                "Direct",
                "Corporate",
                "TA/TO"
            ],
            index=2
        )

        cust_type = st.selectbox(
            "Customer Type",
            options=[
                "Transient",
                "Contract",
                "Transient-Party"
            ]
        )

    if hotel == "City Hotel":
        agent_options = [0, 9, 1]
    else:
        agent_options = [0, 240]

    booked_agent = st.selectbox(
        "Booking Agent",
        options=agent_options,
        format_func=lambda x: "No Agent / Other Agents" if x == 0 else str(x)
    )


# ======================================================
# BOOKING HISTORY & REQUESTS
# ======================================================

with row2_right, st.container(border=True, key="history_card"):

    st.subheader("Booking History & Requests")

    col1, col2 = st.columns(2)

    with col1:

        prev_cancel = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=26,
            value=0,
            step=1
        )

        book_change = st.number_input(
            "Booking Changes",
            min_value=0,
            max_value=18,
            value=0,
            step=1
        )

    with col2:

        prev_NA_cancel = st.number_input(
            "Previous Non-Canceled Bookings",
            min_value=0,
            max_value=72,
            value=0,
            step=1
        )

        req_park_spaces = st.number_input(
            "Required Parking Spaces",
            min_value=0,
            max_value=min(2, adults),
            value=0,
            step=1
        )

    tot_spc_req = st.number_input(
        "Total Special Requests",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )

    total_previous_bookings = (
        prev_cancel + prev_NA_cancel
    )

    st.caption(
        f"Total Previous Bookings: {total_previous_bookings}"
    )


# ==================================================
# PREDICTION BUTTON
# ==================================================

st.write("")
predict_button = st.button(
    "Predict Cancellation Risk",
    type="primary",
    width="stretch"
)

# ==================================================
# PREDICTION RESULT
# ==================================================

if predict_button:
    # Input Validation
    if adults + children + babies == 0:
        st.error("Total guests must be at least 1.")
        st.stop()

    if total_nights <= 0:
        st.error("Stay duration must be at least 1 night.")
        st.stop()

    if lead_time < 0:
        st.error("Check-in date cannot be before the booking date.")
        st.stop()

    if weekend_nights > 10 or weekday_nights > 22:
        st.error("Stay duration exceeds the supported limit.")
        st.stop()

    # Input DataFrame
    input_df = pd.DataFrame([{
        "hotel": hotel,
        "meal": meal,
        "market_seg": market_seg,
        "dist_channel": dist_channel,
        "is_rpt_guest": is_rpt_guest,
        "rsv_room": rsv_room,
        "dep_type": dep_type,
        "cust_type": cust_type,
        "continent": continent,
        "is_holiday_day": is_holiday_day,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": weekday_nights,
        "lead_time": lead_time,
        "prev_cancel": prev_cancel,
        "prev_NA_cancel": prev_NA_cancel,
        "book_change": book_change,
        "req_park_spaces": req_park_spaces,
        "tot_spc_req": tot_spc_req,
        "is_domestic": is_domestic,
        "adults": adults,
        "children": children,
        "babies": babies,
        "booked_agent": booked_agent
    }])


    # Model Prediction

    probabilities = model.predict_proba(input_df)[0]

    cancellation_probability = float(probabilities[1])

    prediction = int(
        cancellation_probability >= threshold
    )

    probability = cancellation_probability * 100

    if probability < 0.1:
        probability_display = "&lt;0.1%"
    elif probability > 99.9:
        probability_display = "&gt;99.9%"
    else:
        probability_display = f"{probability:.1f}%"


    if probability < threshold * 100:
        risk_level = "Low Cancellation Risk"
        recommendation = "Proceed with standard reservation procedures."
    else:
        risk_level = "High Cancellation Risk"
        recommendation = "Contact the guest to reconfirm their reservation."

    with st.container(border=True, key="result_card"):
        st.subheader("Prediction Result")
        st.caption(
            "Cancellation risk assessment based on reservation details."
        )
        result_left, result_right = st.columns(2)

        with result_left:
            st.html(f"""
                <div class="probability-card">
                    <div class="probability-label">
                        Cancellation Probability
                    </div>

                    <div class="probability-value">
                        {probability_display}
                    </div>
                </div>
            """)

            risk_class = (
                "risk-low"
                if probability < threshold * 100
                else "risk-high"
            )

            st.html(f"""
                <div class="risk-badge-wrapper">
                    <div class="risk-badge {risk_class}">
                        {risk_level}
                    </div>
                </div>
            """)

            st.html(f"""
                <div class="probability-threshold">
                    Decision Threshold: {threshold * 100:.2f}%
                </div>
            """)

        with result_right:
            st.html("""
                <div class="gauge-title">
                    Risk Assessment
                </div>
            """)
            fig = go.Figure(go.Indicator(
                mode="gauge",
                value=probability,

                gauge={
                    "axis": {
                    "range": [0, 100],
                    "tickvals": [0, threshold * 100, 100],
                    "ticktext": ["0%", f"{threshold * 100:.2f}%", "100%"],
                    "tickcolor": "#132940"
                    },

                    "bar": {
                        "color": "#132940",
                        "thickness": 0.3
                    },

                    "bgcolor": "white",
                    "borderwidth": 0,

                    "steps": [
                        {"range": [0, threshold * 100], "color": "#A8DFC0"},
                        {"range": [threshold * 100, 100], "color": "#EDA6A6"}
                    ]
                }
            ))

            fig.update_layout(
                height=220,
                margin=dict(l=35, r=35, t=15, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#132940")
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False}
            )

            st.html("""
                <div class="gauge-legend">

                    <div class="legend-item">
                        <span class="legend-color"
                              style="background-color: #A8DFC0;">
                        </span>
                        Low Risk
                    </div>

                    <div class="legend-item">
                        <span class="legend-color"
                              style="background-color: #EDA6A6;">
                        </span>
                        High Risk
                    </div>

                </div>

                <div class="gauge-caption">
                    Estimated probability of reservation cancellation.
                </div>
            """)

        st.divider()
        st.markdown("#### Recommended Action")
        st.info(recommendation)
