import joblib
import pandas as pd
import streamlit as st

model = joblib.load("rent_model.pkl")
df = pd.read_csv("House_Rent_Dataset.csv")

st.title("Fair Rent Checker")
city = st.selectbox("City", sorted(df["City"].unique()))
data = df[df["City"] == city]

row = {
    "City": city,
    "Area Locality": st.selectbox("Locality", sorted(data["Area Locality"].unique())),
    "BHK": st.number_input("BHK", 1, 6, 2),
    "Size": st.number_input("Size (sq ft)", 100, 8000, 900),
    "Bathroom": st.number_input("Bathrooms", 1, 10, 2),
    "floor_no": st.number_input("Floor (0 = ground)", -2, 80, 1),
    "total_floors": st.number_input("Total floors", 1, 90, 4),
    "Area Type": st.selectbox("Area type", sorted(df["Area Type"].unique())),
    "Furnishing Status": st.selectbox("Furnishing", sorted(df["Furnishing Status"].unique())),
    "Tenant Preferred": st.selectbox("Tenant", sorted(df["Tenant Preferred"].unique())),
}
asking = st.number_input("Asking rent (₹ per month)", 1000, 4000000, 20000)

if st.button("Check"):
    pred = model.predict(pd.DataFrame([row]))[0]
    st.metric("Estimated rent", f"₹{pred:,.0f}")
    if asking > pred * 1.2:
        st.error("Looks overpriced")
    elif asking < pred * 0.8:
        st.success("Looks cheap. Verify the listing.")
    else:
        st.info("Looks fair")