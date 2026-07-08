import streamlit as st

from utils.recommendation import recommend

emotion=st.selectbox(
"Predicted Emotion",
["Happy","Sad","Calm","Excited"]
)

st.write("Recommended Songs")

for song in recommend(emotion):

    st.write(song)