# app.py - AI Image Caption Generator
import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

st.set_page_config(page_title="AI Image Caption Generator", layout="centered")
st.title("🖼️ AI Image Caption Generator")

# Load model (cached for better performance)
@st.cache_resource
def load_model():
    st.info("🔄 Loading AI model for the first time... (this may take 1-2 minutes)")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return processor, model, device

try:
    processor, model, device = load_model()
    st.success("✅ AI model loaded successfully!")
    
    st.markdown("Upload an image below and I'll generate a descriptive caption for it using AI.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file", 
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG (Max 200MB)"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        
        # Show image in a nice layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="📸 Your Image", use_column_width=True)
        
        with col2:
            st.markdown("### 🤖 AI Analysis")
            
            # Generate caption
            with st.spinner("🔍 Analyzing image and generating caption..."):
                try:
                    # Process the image
                    inputs = processor(images=image, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    # Generate caption with better parameters
                    outputs = model.generate(
                        **inputs, 
                        max_new_tokens=50, 
                        num_beams=4,
                        early_stopping=True
                    )
                    caption = processor.decode(outputs[0], skip_special_tokens=True)
                    
                    # Display result with nice formatting
                    st.success("🎯 **Caption Generated:**")
                    st.markdown(f"*\"{caption}\"*")
                    
                    # Optional: Show confidence or additional info
                    device_info = "🖥️ CPU" if device.type == "cpu" else "⚡ GPU"
                    st.info(f"Processed using: {device_info}")
                    
                except Exception as e:
                    st.error(f"❌ Error generating caption: {str(e)}")
                    st.info("💡 Try uploading a different image or check your internet connection.")
    
    else:
        st.info("👆 Upload an image to get started!")
        
        # Show example of what to expect
        st.markdown("### 💡 What to expect:")
        st.markdown("""
        - 🐱 Animals: *"a cat sitting on a couch"*
        - 🌆 Landscapes: *"a sunset over the ocean"*  
        - 👥 People: *"a person holding a phone"*
        - 🏢 Objects: *"a red car parked in front of a building"*
        """)

except Exception as e:
    st.error(f"❌ Failed to load AI model: {str(e)}")
    st.info("💡 Make sure you have installed: `pip install transformers torch torchvision`")

# Footer
st.markdown("---")
st.markdown("*🚀 Built with Hugging Face BLIP model and Streamlit*")
st.markdown("*Perfect for your AI/ML project portfolio!* 📋")
