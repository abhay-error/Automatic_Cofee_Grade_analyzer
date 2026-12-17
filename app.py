"""Streamlit app: upload a photo of a green coffee bean and get its grade.

    streamlit run app.py
"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from coffee_grader import GRADES
from coffee_grader.model import grade_image, load_model

st.set_page_config(page_title="Coffee Grade Analyzer", page_icon="☕", layout="centered")
st.title("Coffee bean grade analyzer")
st.caption("Photograph one green (pre-roast) bean on a plain light background. Grades: A Premium, B Good, C Standard, D Defective.")


@st.cache_resource
def get_model():
    return load_model()


try:
    bundle = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

up = st.file_uploader("Bean photo", type=["jpg", "jpeg", "png"])
if up:
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    try:
        r = grade_image(bundle, img)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    overlay = r["image"].copy()
    cv2.drawContours(overlay, [r["contour"]], -1, (0, 200, 0), 3)
    c1, c2 = st.columns([3, 2])
    c1.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Detected bean", use_container_width=True)
    c2.metric("Grade", f"{r['grade']}: {r['label']}")
    c2.metric("Confidence", f"{r['confidence']:.0%}")
    st.bar_chart(pd.Series({f"{g} {GRADES[g]}": p for g, p in r["probabilities"].items()}))
    if r["confidence"] < 0.5:
        st.info("Low confidence. Retake the photo with even lighting and the bean fully in frame.")
