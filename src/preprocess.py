import cv2
import albumentations as A

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)   # ImageNet statistics
STD = (0.229, 0.224, 0.225)

def remove_hair(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img_bgr, mask, 1, cv2.INPAINT_TELEA)

train_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(),
    A.VerticalFlip(),
    A.Rotate(limit=90, p=0.7),
    A.ColorJitter(0.2, 0.2, 0.2, 0.05, p=0.5),
    A.Normalize(mean=MEAN, std=STD),
])

eval_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=MEAN, std=STD),
])

# Rare classes get stronger augmentation (akiec, df, vasc, bcc)
RARE_CLASSES = {"akiec", "df", "vasc", "bcc"}

heavy_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(),
    A.VerticalFlip(),
    A.RandomRotate90(),
    A.Rotate(limit=180, p=0.8),
    A.ColorJitter(0.3, 0.3, 0.3, 0.1, p=0.7),
    A.Normalize(mean=MEAN, std=STD),
])

def get_train_transform(label):
    return heavy_tf if label in RARE_CLASSES else train_tf
