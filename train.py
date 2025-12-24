import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import pickle

DATASET = "dataset"

X, y = [], []

for person in os.listdir(DATASET):
    person_dir = os.path.join(DATASET, person)
    if not os.path.isdir(person_dir):
        continue

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 128))

        features = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2)
        )

        X.append(features)
        y.append(person)

le = LabelEncoder()
y_enc = le.fit_transform(y)

model = SVC(kernel="linear", probability=True)
model.fit(X, y_enc)

with open("model.pkl", "wb") as f:
    pickle.dump((model, le), f)

print("✅ Модель обучена")
