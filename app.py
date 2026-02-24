import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import random
model = load_model("waste_classifier.h5", compile=False)
classes = ["cardboard", "paper", "plastic", "trash"]
reuse_data = {
    "cardboard": {
        "suggestions": [
            "Recycle into new cardboard or paper products.",
            "Shred and use as compost material.",
            "Reuse for crafts like making desk organizers or gift boxes."
        ],
        "craft_ideas": [
            {"idea": "Create a DIY desk organizer from cardboard pieces.",
             "video": "https://www.youtube.com/embed/lxBbJKS8gBw"},
            {"idea": "Make a handmade gift box using old cardboard.",
             "video": "https://www.youtube.com/embed/PEE8gWIEgmE"}
        ]
    },
    "paper": {
        "suggestions": [
            "Recycle into tissues or packaging materials.",
            "Reuse paper for crafts and origami projects.",
            "Make DIY organizers or paper flowers from waste paper."
        ],
        "craft_ideas": [
            {"idea": "Make paper flowers using waste paper.",
             "video": "https://www.youtube.com/embed/fFCjfcQyb6k"},
            {"idea": "Create a recycled notebook from used papers.",
             "video": "https://www.youtube.com/embed/PMqJp4abfy4"}
        ]
    },
    "plastic": {
        "suggestions": [
            "Recycle at your nearest plastic recycling facility.",
            "Repurpose bottles into planters or storage containers.",
            "Reuse plastic for crafts like making bird feeders."
        ],
        "craft_ideas": [
            {"idea": "Make a flower pot using an old plastic bottle.",
             "video": "https://www.youtube.com/embed/MOQcQDHIjFs"},
            {"idea": "Create a bird feeder using a plastic bottle.",
             "video": "https://www.youtube.com/embed/9DKzHucqY1I"}
        ]
    },
    "trash": {
        "suggestions": [
            "Dispose responsibly to avoid pollution.",
            "Segregate to reduce landfill waste.",
            "Try composting organic waste instead."
        ],
        "craft_ideas": []
    }
}
st.title("♻ Waste Classifier & Reuse Suggestions")
st.write("Upload an image of waste to get classification, confidence, and eco-friendly reuse/craft ideas.")

uploaded_file = st.file_uploader("📸 Upload an image...", type=["jpg", "jpeg", "png"])
if uploaded_file:
    try:
        img = Image.open(uploaded_file).convert("RGB").resize((128, 128))
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  
        prediction = model.predict(img_array)[0]
        class_index = np.argmax(prediction)
        class_name = classes[class_index]
        confidence = prediction[class_index] * 100
        st.success(f"🧩 Prediction: {class_name.capitalize()} ({confidence:.2f}% confidence)")
        st.subheader("📊 Prediction Confidence for all classes:")
        for idx, cls in enumerate(classes):
            percent = int(prediction[idx] * 100)
            st.write(f"{cls.capitalize()}: {percent}%")
            st.progress(percent)
        suggestion = random.choice(reuse_data[class_name]["suggestions"])
        st.info(f"💡 Suggestion: {suggestion}")
        if reuse_data[class_name]["craft_ideas"]:
            craft_item = random.choice(reuse_data[class_name]["craft_ideas"])
            st.markdown(f"🎨 *Craft Idea:* {craft_item['idea']}")
            st.markdown("🎥 *Watch Tutorial:*")
            st.video(craft_item["video"])
        else:
            st.markdown("✅ Follow the suggestion above to reuse responsibly!")
    except Exception as e:
        st.error(f"❌ Error: {e}")
else:
    st.warning("📂 Please upload an image to classify.")
