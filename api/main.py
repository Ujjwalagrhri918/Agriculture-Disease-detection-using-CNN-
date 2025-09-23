from fastapi import FastAPI, File, UploadFile
import uvicorn 
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

MODEL = tf.keras.models.load_model('../Training/my_model.keras')

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

app = FastAPI();

@app.get("/ping")
async def ping():
    return "Hello World"

# converts the raw bytes of the file into PIL image and then into numpy array
def read_file_as_image(data) -> np.ndarray: # expexted to return numpy array
    image = np.array(Image.open(BytesIO(data)))
    return image

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0) # model accepts the input img as batches . convert 1d to 2d

    predictions = MODEL.predict(img_batch)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])*100

    return {
        'class' : predicted_class,
        'confidence' : float(confidence)
    }


if __name__ == "__main__":
    uvicorn.run(app, host= "localhost", port = 8000)

