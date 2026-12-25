"""Frontend for the FastAPI waste classifier."""
import os
import requests
import streamlit as st

st.set_page_config(page_title="Waste Image Classification",page_icon="♻️")
st.title("Waste Image Classification")
st.write("Upload a photo of one waste item to view its predicted category and model scores.")
mode=st.radio("Task",["Waste image","Recycling document type"])
uploaded=st.file_uploader("Image",type=["jpg","jpeg","png","webp"])
if uploaded:
    st.image(uploaded,caption="Uploaded image",width=280)
    if st.button("Classify image"):
        try:
            route="/predict" if mode=="Waste image" else "/documents/predict"
            response=requests.post(os.environ.get("API_URL","http://127.0.0.1:8000")+route,
                files={"file":(uploaded.name,uploaded.getvalue(),uploaded.type)},timeout=60)
            response.raise_for_status()
            result=response.json()
            st.subheader(result["category"])
            st.write(f'Model score {result["score"]:.1%}')
            st.bar_chart(result["scores"])
        except requests.RequestException as exc:
            st.error(f"Prediction request failed. Check the API address and image. {exc}")
st.caption("Scores are uncalibrated and do not guarantee correctness. Check local recycling guidance.")
