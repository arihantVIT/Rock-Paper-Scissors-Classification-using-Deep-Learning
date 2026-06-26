import cv2 as cv 
from keras.models import load_model
import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np
import autopy
import random

wCam = 640
hCam = 320

cap = cv.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

mapping = {
    0 : "Rock",
    1 : "Paper",
    2 : "Scissors"
}


model = load_model("rock_paper_scissors_model.keras")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv.flip(frame, 1)
    #convert to rgb
    frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    
    #DRAWING RECTANGLE TO PLACE HAND IN
    box_size = 220
    x1, y1 = 400, 30
    cv.rectangle(frame, (x1, y1), (x1+box_size, y1+box_size), (0,255,0), 3)
    

    #pre-processing frame
    roi = frame_rgb[y1:y1+box_size, x1:x1+box_size]
    img = cv.resize(roi, (150,150))
    img = img.astype("float32")/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    predicted_class = np.argmax(prediction)
    pred = mapping[predicted_class]
    confidence = np.max(prediction)
    
    cv.putText(frame, f"{pred} {confidence*100:.0f}%", (x1,y1), cv.FONT_HERSHEY_PLAIN, 2, (0,255,0), 3)

    cv.imshow("Webcam", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
