# test.py - Simple test to make sure everything works
import streamlit as st
from PIL import Image

st.title("🧪 Test App - Ready for AI!")
st.write("If you can see this, Streamlit is working!")

# Test file upload (without AI)
uploaded_file = st.file_uploader("Upload an image to test", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Your uploaded image", use_column_width=True)
    st.success("✅ Image upload works! Ready to add AI caption generation.")
    st.info("Next step: Install transformers and torch packages")

st.markdown("---")
st.write("Once the AI packages are installed, we'll add caption generation!")
