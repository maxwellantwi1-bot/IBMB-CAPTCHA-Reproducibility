import os 
import random
import cv2
import numpy as np
import base64

#⏺️  Import logger
from modules.logger import log_event

IMAGE_FOLDER = "static/images"

#⏺️ ---------------- IMAGE ENCODING ----------------
def encode_image(img):
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')


#⏺️ ---------------- BASIC NOISE ----------------
def add_noise(img, intensity=25):
    noise = np.random.normal(0, intensity, img.shape).astype(np.float32)
    noisy_img = img.astype(np.float32) + noise
    return np.clip(noisy_img, 0, 255).astype(np.uint8)


#⏺️ GET ALL IMAGE PATHS FROM CATEGORY FOLDERS
def get_all_image_paths():
    all_images = []

    #⏺️ Loop through categories (car, bus, fruit, etc.)
    categories = os.listdir(IMAGE_FOLDER)

    for category in categories:
        category_path = os.path.join(IMAGE_FOLDER, category)

        #⏺️ Ensure it's a folder
        if os.path.isdir(category_path):
            files = os.listdir(category_path)

        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(category_path, file)
                all_images.append(img_path)

    return all_images


#⏺️ ---------------- TEST 1 (NORMAL CAPTCHA) ----------------
def generate_challenge():
    categories = [c for c in os.listdir(IMAGE_FOLDER) if os.path.isdir(os.path.join(IMAGE_FOLDER, c))]

    target_label = random.choice(categories)

    target_images = []
    other_images = []

    # Separate images
    for category in categories:
        category_path = os.path.join(IMAGE_FOLDER, category)

        for file in os.listdir(category_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(category_path, file)

                if category == target_label:
                    target_images.append((img_path, category))
                else:
                    other_images.append((img_path, category))

    #⏺️  ENSURE at least 2 correct images
    num_target = min(3, len(target_images))
    selected_targets = random.sample(target_images, num_target)

    #⏺️ Fill remaining slots
    remaining = 9 - num_target
    selected_others = random.sample(other_images, min(remaining, len(other_images)))

    selected = selected_targets + selected_others
    random.shuffle(selected)

    processed_images = []
    correct_indices = []

    for i, (path, category) in enumerate(selected):
        img = cv2.imread(path)
        if img is None:
            continue

        noisy_img = add_noise(img, 25)
        encoded_img = encode_image(noisy_img)
        processed_images.append(encoded_img)

        if category == target_label:
            correct_indices.append(i)

    log_event(f"Normal CAPTCHA → Label: {target_label}, Answers: {correct_indices}")

    return {
        "images": processed_images,
        "label": target_label,
        "answers": correct_indices
    }



#⏺️ ---------------- TEST 2 (HARD CAPTCHA) ----------------
def generate_harder_challenge():
    categories = [c for c in os.listdir(IMAGE_FOLDER) if os.path.isdir(os.path.join(IMAGE_FOLDER, c))]

    target_label = random.choice(categories)

    target_images = []
    other_images = []

    for category in categories:
        category_path = os.path.join(IMAGE_FOLDER, category)

        for file in os.listdir(category_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(category_path, file)

                if category == target_label:
                    target_images.append((img_path, category))
                else:
                    other_images.append((img_path, category))

    #⏺️ Ensure at least 2 correct images
    num_target = min(3, len(target_images))
    selected_targets = random.sample(target_images, num_target)

    remaining = 9 - num_target
    selected_others = random.sample(other_images, min(remaining, len(other_images)))

    selected = selected_targets + selected_others
    random.shuffle(selected)

    processed_images = []
    correct_indices = []

    for i, (path, category) in enumerate(selected):
        img = cv2.imread(path)
        if img is None:
            continue

        noisy_img = add_noise(img, 50)
        blurred = cv2.GaussianBlur(noisy_img, (5, 5), 0)

        rows, cols, _ = blurred.shape
        angle = random.randint(-25, 25)
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        rotated = cv2.warpAffine(blurred, M, (cols, rows))

        encoded_img = encode_image(rotated)
        processed_images.append(encoded_img)

        if category == target_label:
            correct_indices.append(i)

    log_event(f"Hard CAPTCHA → Label: {target_label}, Answers: {correct_indices}")

    return {
        "images": processed_images,
        "label": target_label,
        "answers": correct_indices
    }
