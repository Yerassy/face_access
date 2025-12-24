import os
import cv2
import pickle
import pyttsx3
import numpy as np
from skimage.feature import hog
from utils import detect_face

# Настройка озвучивания
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# Пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# Загрузка модели
with open(MODEL_PATH, "rb") as f:
    model, le = pickle.load(f)

# 🔹 Выбор режима
mode = input("Выберите режим (camera/file): ").strip().lower()

if mode == "file":
    IMAGE_PATH = input("Введите путь к изображению: ").strip()
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise IOError("Не удалось загрузить изображение")
    face, rect = detect_face(img)
    faces = [(face, rect, img)]
else:
    # Камера
    cap = cv2.VideoCapture(0)
    faces = []

# Основной цикл
while True:
    if mode == "camera":
        ret, img = cap.read()
        if not ret:
            break
        face, rect = detect_face(img)
    if face is not None:
        features = hog(
            face,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2)
        )
        probs = model.predict_proba([features])[0]
        best = np.argmax(probs)
        confidence = probs[best] * 100
        name = model.classes_[best]

        x, y, w, h = rect

        if confidence < 30:
            # Регистрация нового пользователя
            print("Лицо не найдено. Начинаем регистрацию.")
            new_name = input("Введите имя нового пользователя: ").strip()
            new_dir = os.path.join(DATASET_PATH, new_name)
            os.makedirs(new_dir, exist_ok=True)
            save_path = os.path.join(new_dir, "img1.jpg")
            cv2.imwrite(save_path, face)
            print(f"✅ Новый пользователь {new_name} зарегистрирован!")
            engine.say(f"Новый пользователь {new_name} зарегистрирован")
            engine.runAndWait()
            color = (255, 165, 0)
            text = f"{new_name} зарегистрирован"
            # После регистрации лучше переобучить модель
        else:
            print(f"✅ Добро пожаловать, {name} ({confidence:.1f}%)")
            engine.say(f"Здравствуйте, {name}!")
            engine.runAndWait()
            color = (0, 255, 0)
            text = f"{name} ({confidence:.1f}%)"

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    elif mode == "file" and face is None:
        print("❌ Лицо не найдено в кадре")
        break

    if mode == "camera":
        cv2.imshow("Face Access", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):  # выйти по q
            break
    else:
        cv2.imshow("Face Access", img)
        cv2.waitKey(0)
        break

if mode == "camera":
    cap.release()
cv2.destroyAllWindows()
