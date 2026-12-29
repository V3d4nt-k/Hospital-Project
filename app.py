"""Run with python -m streamlit run app.py."""
from hashlib import sha256
from html import escape
from io import BytesIO

import pandas as pd
import streamlit as st

from generate_data import COLUMNS, CSV, RULES, rooms
from train import train


@st.cache_data(max_entries=2, show_spinner=False)
def read_labels(contents):
    data = pd.read_csv(BytesIO(contents))
    if list(data.columns) != list(COLUMNS):
        raise ValueError("Expected CSV columns in this order: " + ", ".join(COLUMNS))
    if data.empty or data.isna().any().any():
        raise ValueError("Check costs.csv for missing values or empty rows.")
    if data["hospital"].astype(str).str.strip().eq("").any():
        raise ValueError("Every row needs a hospital name.")
    if not set(data["treatment"]).issubset(RULES):
        raise ValueError("A treatment in costs.csv is missing from RULES in generate_data.py.")
    hospitals = data["hospital"].unique().tolist()
    treatments = [key for key in RULES if key in set(data["treatment"])]
    return hospitals, treatments


def money(value):
    return f"₹{value:,}"


def compare(model, hospitals, treatment, age, days, room, illness):
    # Change only the hospital so the comparison stays fair.
    rows = [[treatment, h, room, age, days, illness] for h in hospitals]
    cases = pd.DataFrame(rows, columns=COLUMNS[:-1])
    costs = model.predict(cases).round().astype(int)
    return sorted(zip(costs.tolist(), hospitals))


def chart(results):
    # A zero-based horizontal bar chart also works on small screens.
    results = [(max(0, cost), escape(str(label))) for cost, label in results]
    low, high = results[0][0], results[-1][0]
    html = f"""<div class="panel"><small>LOWEST ESTIMATE</small>
    <h2>{results[0][1]} · {money(low)}</h2>
    Save {money(high - low)} compared with {results[-1][1]}</div>"""
    for cost, hospital in results:
        color = "#0b947c" if cost == low else "#647fd0"
        html += f"""<div class="line"><b>{hospital}</b>
        <b>{money(cost)}</b></div><div class="track">
        <div style="width:{100 * cost / max(high, 1)}%;background:{color};
        height:100%;border-radius:8px"></div></div>"""
    st.html(html)


def main():
    st.set_page_config(page_title="Pune | Treatment costs", layout="wide")
    try:
        contents = CSV.read_bytes()
        hospitals, treatments = read_labels(contents)
    except FileNotFoundError:
        st.error("Put costs.csv in the same folder as generate_data.py.")
        return
    except (OSError, ValueError) as exc:
        st.error(f"Could not load costs.csv. {exc}")
        return

    st.html("""<style>
    .block-container{max-width:1110px;padding:3.6rem 5% 2rem}
    .panel{padding:18px 22px;background:#dcf6ee;color:#104f49;
           border-radius:16px;font-size:15px}
    .panel h2{color:#104f49;padding:5px 0;font-size:1.55rem}
    .line{display:flex;justify-content:space-between;margin:17px 0 6px}
    .track{background:#8795aa30;height:10px;border-radius:8px}
    small{font-weight:700;letter-spacing:1.6px}
    </style><small>PUNE DISTRICT &nbsp; / &nbsp; """ + f"{len(hospitals):02d} HOSPITALS</small>")
    st.title("Compare treatment costs")
    st.caption("Educational demo using simulated costs. Hospital names are labels only. "
               "Estimates are not verified hospital charges or medical advice.")
    left, right = st.columns([4, 5], gap="large")
    with left:
        st.subheader("Patient details")
        name = st.selectbox("Treatment", treatments)
        _, a, b, d, e = RULES[name]
        age = st.number_input(f"Age in years ({a}–{b})", a, b,
                              max(a, 30), key="age" + name)
        days = st.number_input(f"Nights admitted ({d}–{e})", d, e, d,
                               disabled=d == e, key="stay" + name)
        room = st.selectbox("Room type", rooms(days), disabled=days == 0)
        illness = st.radio("Existing illness", ["No", "Yes"], horizontal=True)
        allowed = True
        if "delivery" in name.lower():
            allowed = st.checkbox("This scenario is for a pregnant patient",
                                  key="confirm" + name)
        st.caption("Limits describe our sample only. Zero nights means day care.")
    with right:
        st.subheader("Estimated bills")
        if not allowed:
            st.info("Confirm the pregnancy scenario to compare delivery costs.")
            return
        if age is None or days is None or not (a <= age <= b and d <= days <= e):
            st.warning("Enter age and stay within the displayed limits.")
            return
        stamp = sha256(contents).hexdigest()
        model, winner, table = cached_model(stamp)
        chart(compare(model, hospitals, name, age, days, room, illness))
        st.caption("Bars start at ₹0. Savings compare the lowest and highest bills.")
    with st.expander("How the estimates work"):
        st.write(f"{winner} had the lower validation MAE. "
                 "Both models learned from simulated bills. "
                 "MAE and RMSE are in rupees. R² is unitless.")
        st.table(table.round(4))


@st.cache_resource(max_entries=2, show_spinner="Learning from simulated bills…")
def cached_model(stamp):
    return train()


if __name__ == "__main__":
    main()
