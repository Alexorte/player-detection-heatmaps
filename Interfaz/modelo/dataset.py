import random
import numpy as np
import cv2

IMG_SIZE = 32
SAMPLES = 25000
GREEN = (40, 140, 40) 
BLUE  = (255, 0, 0)
RED   = (0, 0, 255)
WHITE = (255, 255, 255)

def generate_sample(target_dorsal, target_team):
    img = np.full((IMG_SIZE, IMG_SIZE, 3), GREEN, dtype=np.uint8)

    team = random.choice(["home", "away"])
    color = BLUE if team == "home" else RED

    is_target = False
    if random.random() < 0.5:
        dorsal = target_dorsal
        if team == target_team:
            is_target = True
    else:
        options = [str(i) for i in range(1, 24) if str(i) != target_dorsal]
        dorsal = random.choice(options)
        is_target = False

    # Variación de posición del círculo
    cx = 16 + random.randint(-3, 3)
    cy = 16 + random.randint(-3, 3)
    
    # Variación de tamaño del círculo
    radius = random.randint(11, 15)
    cv2.circle(img, (cx, cy), radius, color, -1)
    
    # Variación de escala y grosor del dorsal
    font_scale = random.uniform(0.55, 0.90) if len(dorsal) == 1 else random.uniform(0.45, 0.70)
    thickness = random.choice([1, 2, 2]) # A veces más fino, a veces más grueso
    
    (tw, th), _ = cv2.getTextSize(dorsal, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = cx - tw // 2
    ty = cy + th // 2
    cv2.putText(img, dorsal, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, WHITE, thickness, cv2.LINE_AA)

    # Rotación aleatoria
    angle = random.uniform(-15, 15)
    c = IMG_SIZE // 2
    M = cv2.getRotationMatrix2D((c, c), angle, 1.0)
    img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderValue=GREEN)

    # Ruido
    if random.random() < 0.5:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img, 1 if is_target else 0

# Generamos dataset
def generate_dataset(dorsal, team):
    X, y = [], []
    for _ in range(SAMPLES):
        img, label = generate_sample(dorsal, team)
        X.append(img)
        y.append(label)

    return X, y
