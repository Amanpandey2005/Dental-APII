from fastapi import FastAPI, File, UploadFile,HTTPException
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io


# -----------------------------
# FastAPI Application
# -----------------------------

app = FastAPI(
    title="Dental Disease Detection API",
    description="API for detecting dental diseases from images",
    version="1.0.0"
)


# -----------------------------
# Load Model
# -----------------------------

MODEL_PATH = "best_model.h5"

model = load_model(MODEL_PATH)


# -----------------------------
# Class Names
# -----------------------------

class_names = [
    "Calculus",
    "Dental Caries",
    "Ulcer"
]


# -----------------------------
# Home Endpoint
# -----------------------------

@app.get("/")
def home():

    return {
        "message": "Dental Disease Detection API is running"
    }


# -----------------------------
# Prediction Endpoint
# -----------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    allowed_types = [
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
         raise HTTPException(
        status_code=400,
        detail="Only JPG, PNG and WEBP images are allowed"
    )

    # Read uploaded image
    image_bytes = await file.read()

    # Convert bytes to PIL image
    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Resize image
    image = image.resize((224, 224))

    # Convert image to numpy array
    img_array = np.array(image)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Normalize
    img_array = img_array / 255.0

    # Prediction
    prediction = model.predict(img_array)

    # Find predicted class
    predicted_index = np.argmax(prediction)

    prediction_label = class_names[predicted_index]

    # Confidence
    confidence = float(np.max(prediction) * 100)

    
    # -----------------------------
    # Confidence Threshold = 75%
    # -----------------------------

    if confidence < 75:

        return {
            "prediction": None,
            "confidence": confidence,
            "message": "This image does not seem related to dental diseases."
        }

    # Valid prediction
    return {
        "prediction": prediction_label,
        "confidence": confidence,
        "message": "Dental disease detected."
    }