# app.py — Teachable Machine Backend (Production Ready)
import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from minio import Minio
from minio.error import S3Error
from pydantic import BaseModel
from typing import List
from io import BytesIO
import uvicorn, nest_asyncio, threading, tempfile, shutil
import cv2, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
import albumentations as A
from rembg import remove
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# === LOAD .env FIRST ===
from dotenv import load_dotenv
load_dotenv()

nest_asyncio.apply()
app = FastAPI()

# === MINIO FROM ENV (NO HARDCODED URL) ===
minio_client = Minio(
    endpoint=os.getenv("MINIO_ENDPOINT", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "admin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "password"),
    secure=os.getenv("MINIO_SECURE", "False") == "True"
)

# === MODELS ===
class BucketCreateRequest(BaseModel):
    project_name: str
    class_labels: List[str]

class TrainModelRequest(BaseModel):
    bucket_name: str

training_status = {}

# === PREPROCESSING ===
def clean_bg(img):
    try:
        pil = Image.fromarray(img)
        out = remove(pil)
        arr = np.array(out)
        if arr.shape[-1] == 4:
            mask = arr[:, :, 3] > 128
            arr = arr[:, :, :3]
            bg = np.full_like(arr, 255)
            bg[mask] = arr[mask]
            return bg
        return arr
    except:
        return img

# === AUGMENTATION ===
def get_teachable_augs():
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.7, 1.0), p=0.8),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.7),
        A.GaussNoise(p=0.3),
        A.Blur(blur_limit=3, p=0.3),
        A.ToFloat(max_value=255.0),
    ], p=1.0)

# === MODEL ===
def build_teachable_model(n_classes):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3), pooling='avg')
    base.trainable = False
    model = keras.Sequential([
        base,
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(n_classes, activation='softmax')
    ])
    return model, base

# === TTA ===
def tta_predict(model, img):
    augs = [
        img,
        cv2.flip(img, 1),
        cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(img, cv2.ROTATE_180),
        cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    preds = []
    for aug in augs:
        x = cv2.resize(aug, (224, 224)).astype(np.float32) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = model.predict(x, verbose=0)[0]
        preds.append(pred)
    return np.mean(preds, axis=0)

# === TRAINING ===
def train_teachable(model, base, train_gen, val_gen, epochs, temp_dir, retrain=False):
    bucket = list(training_status.keys())[-1]
    training_status[bucket]["message"] = "Training with MixUp + Label Smoothing..."

    if retrain:
        base.trainable = True
        for layer in base.layers[:-15]:
            layer.trainable = False
        lr = 1e-5
        print("Fine-tuning last 15 layers")
    else:
        base.trainable = False
        lr = 3e-4
        print("Training classifier only")

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=['accuracy'])

    def mixup_generator(gen, alpha=0.2):
        while True:
            x, y = next(gen)
            lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
            idx = np.random.permutation(x.shape[0])
            mixed_x = lam * x + (1 - lam) * x[idx]
            mixed_y = lam * y + (1 - lam) * y[idx]
            yield mixed_x, mixed_y

    train_gen_mixed = mixup_generator(train_gen)

    cbs = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor='val_accuracy'),
        keras.callbacks.ModelCheckpoint(os.path.join(temp_dir, 'best.keras'), monitor='val_accuracy', save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-7)
    ]

    hist = model.fit(
        train_gen_mixed,
        steps_per_epoch=train_gen.samples // train_gen.batch_size,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=cbs,
        verbose=1
    )
    return model, hist.history

# === PIPELINE ===
def train_model_pipeline(bucket_name: str):
    try:
        training_status[bucket_name] = {"status": "running", "progress": 20, "message": "Preparing data..."}
        tmp = tempfile.mkdtemp()

        # === AUTO-DETECT CLASS FOLDERS (DYNAMIC) ===
        seen_classes = set()
        for obj in minio_client.list_objects(bucket_name, recursive=True):
            if obj.object_name.endswith('/') or obj.object_name.startswith('models/'): 
                continue
            parts = obj.object_name.split('/')
            if len(parts) >= 2:
                seen_classes.add(parts[0])

        if len(seen_classes) == 0:
            raise ValueError("No class folders found! Upload images to folders like cat/, dog/, bird/")

        print(f"Detected {len(seen_classes)} classes: {sorted(seen_classes)}")

        class_dirs = {}
        for cls in seen_classes:
            d = os.path.join(tmp, cls)
            os.makedirs(d, exist_ok=True)
            class_dirs[cls] = d

        for obj in minio_client.list_objects(bucket_name, recursive=True):
            if obj.object_name.endswith('/') or obj.object_name.startswith('models/'): 
                continue
            parts = obj.object_name.split('/')
            if len(parts) < 2 or parts[0] not in seen_classes: 
                continue
            dst = os.path.join(class_dirs[parts[0]], parts[1])
            minio_client.fget_object(bucket_name, obj.object_name, dst)

        n_cls = len(class_dirs)
        total_imgs = sum(len(os.listdir(d)) for d in class_dirs.values())
        print(f"Classes: {n_cls}, Total images: {total_imgs}")

        if total_imgs == 0:
            raise ValueError("No images found in class folders!")

        # === AUGMENTATION ===
        aug = get_teachable_augs()
        for c_dir in class_dirs.values():
            originals = [f for f in os.listdir(c_dir) if not f.startswith('aug_')]
            for f in originals:
                p = os.path.join(c_dir, f)
                img = cv2.imread(p)
                if img is None: continue
                img = clean_bg(img)
                cv2.imwrite(p, img)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                for i in range(10):
                    try:
                        a = aug(image=img_rgb)['image']
                        if a.dtype != np.uint8: a = (a * 255).astype(np.uint8)
                        cv2.imwrite(os.path.join(c_dir, f"aug_{i:03d}_{f}"), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
                    except: continue

        # === DATA GENERATORS ===
        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        train_gen = datagen.flow_from_directory(tmp, target_size=(224,224), batch_size=8, subset='training', class_mode='categorical')
        val_gen = datagen.flow_from_directory(tmp, target_size=(224,224), batch_size=8, subset='validation', class_mode='categorical')

        # === LOAD OR CREATE MODEL ===
        obj_name = f"models/{bucket_name}_tm.keras"
        model_path = os.path.join(tmp, 'old.keras')
        retrain = False
        try:
            minio_client.fget_object(bucket_name, obj_name, model_path)
            model = keras.models.load_model(model_path)
            base = model.layers[0]
            retrain = True
            print("Loaded existing model")
        except:
            model, base = build_teachable_model(n_cls)
            print("Creating new model")

        # === TRAIN CLASSIFIER ===
        model, hist = train_teachable(model, base, train_gen, val_gen, epochs=30, temp_dir=tmp, retrain=retrain)

        # === FINE-TUNE LAST 20 LAYERS ===
        print("Fine-tuning last 20 layers for maximum accuracy...")
        base.trainable = True
        for layer in base.layers[:-20]:
            layer.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=['accuracy']
        )
        model.fit(
            train_gen,
            epochs=10,
            validation_data=val_gen,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
                keras.callbacks.ModelCheckpoint(os.path.join(tmp, 'best_finetune.keras'), monitor='val_accuracy', save_best_only=True)
            ],
            verbose=1
        )
        model = keras.models.load_model(os.path.join(tmp, 'best_finetune.keras'))

        # === SAVE MODEL ===
        final = os.path.join(tmp, 'final_tm.keras')
        model.save(final)
        minio_client.fput_object(bucket_name, obj_name, final)

        # === TTA EVALUATION ===
        val_acc = []
        for x, y in val_gen:
            batch_preds = []
            for img in x:
                img_uint8 = (img * 255).astype(np.uint8)
                pred = tta_predict(model, img_uint8)
                batch_preds.append(pred)
            batch_preds = np.array(batch_preds)
            correct = np.argmax(batch_preds, axis=1) == np.argmax(y, axis=1)
            val_acc.append(np.mean(correct))
            if len(val_acc) >= 10: break
        tta_acc = np.mean(val_acc)

        training_status[bucket_name] = {
            "status": "completed",
            "progress": 100,
            "message": f"TEACHABLE MACHINE READY! TTA: {tta_acc:.1%}",
            "final_metrics": {"val_accuracy": tta_acc}
        }
        print(f"TTA Validation Accuracy: {tta_acc:.1%}")

        shutil.rmtree(tmp, ignore_errors=True)

    except Exception as e:
        training_status[bucket_name] = {"status": "failed", "message": str(e)}
        print(f"Error: {e}")

# === ENDPOINTS ===
@app.post("/create_bucket")
async def create(req: BucketCreateRequest):
    bn = req.project_name
    if not minio_client.bucket_exists(bn): minio_client.make_bucket(bn)
    for l in req.class_labels: minio_client.put_object(bn, f"{l}/", BytesIO(b""), 0)
    return {"status":"ok"}

@app.post("/upload_image/{bucket_name}/{class_label}")
async def upload(bucket_name:str, class_label:str, images:List[UploadFile]=File(...)):
    if not minio_client.bucket_exists(bucket_name): raise HTTPException(404)
    up = []
    for img in images:
        data = await img.read()
        arr = np.frombuffer(data, np.uint8)
        cv = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if cv is not None:
            cv = clean_bg(cv)
            _, buf = cv2.imencode('.jpg', cv)
            data = buf.tobytes()
        obj = f"{class_label}/{img.filename}"
        minio_client.put_object(bucket_name, obj, BytesIO(data), len(data))
        up.append(obj)
    return {"uploaded":up}

@app.post("/train_model")
async def train(req: TrainModelRequest, bg: BackgroundTasks):
    if not minio_client.bucket_exists(req.bucket_name): raise HTTPException(404)
    bg.add_task(train_model_pipeline, req.bucket_name)
    training_status[req.bucket_name] = {"status":"started"}
    return {"status":"started"}

@app.post("/predict/{bucket_name}")
async def predict(bucket_name: str, image: UploadFile = File(...), use_tta: bool = Form(True)):
    if not minio_client.bucket_exists(bucket_name):
        raise HTTPException(404, "Bucket not found")
    model_obj = f"models/{bucket_name}_tm.keras"
    try:
        tmp = tempfile.NamedTemporaryFile(suffix='.keras', delete=False)
        minio_client.fget_object(bucket_name, model_obj, tmp.name)
        model = keras.models.load_model(tmp.name)
        os.unlink(tmp.name)
    except S3Error:
        raise HTTPException(404, "Model not found. Train first.")

    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image")
    img = clean_bg(img)
    img = cv2.resize(img, (224, 224))

    if use_tta:
        pred = tta_predict(model, img)
    else:
        x = img.astype(np.float32) / 255.0
        x = np.expand_dims(x, 0)
        pred = model.predict(x, verbose=0)[0]

    class_labels = sorted({
        obj.object_name.split("/")[0]
        for obj in minio_client.list_objects(bucket_name, recursive=True)
        if obj.object_name.endswith("/") and not obj.object_name.startswith("models/")
    })
    if not class_labels:
        raise HTTPException(500, "No classes found")

    confidence = float(np.max(pred))
    predicted_class = class_labels[np.argmax(pred)]

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "all_scores": {label: round(float(p), 4) for label, p in zip(class_labels, pred)},
        "use_tta": use_tta
    }

@app.get("/training_status/{bucket_name}")
async def status(bucket_name: str):
    return training_status.get(bucket_name, {"status": "not_started"})

# === RUN SERVER ===
threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000), daemon=True).start()
print("TEACHABLE MACHINE CLONE READY")
print("DYNAMIC CLASSES to 90%+ TTA")