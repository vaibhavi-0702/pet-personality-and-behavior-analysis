import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- 1. SETUP PATHS ---
DATA_DIR = 'dataset/train' 
VAL_DIR = 'dataset/valid' 

if not os.path.exists(DATA_DIR):
    print(f"❌ Error: Cannot find dataset at '{DATA_DIR}'.")
    exit()

# --- 2. PREPARE DATA ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

print("Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'  # <--- THIS is crucial for 4 classes
)

print("Loading validation data...")
val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'  # <--- THIS is crucial for 4 classes
)

# This will print exactly what folders Keras found
print("🔍 Classes detected by Keras:", train_generator.class_indices)

if len(train_generator.class_indices) != 4:
    print(f"❌ ERROR: Keras only found {len(train_generator.class_indices)} classes instead of 4.")
    print("Make sure your folders are named exactly: angry, happy, relaxed, sad")
    exit()

# --- 3. BUILD THE MODEL ---
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(4, activation='softmax') # 4 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- 4. TRAIN ---
print("Starting training...")
history = model.fit(train_generator, validation_data=val_generator, epochs=10)

# --- 5. SAVE ---
model.save('fursense_model_v2.h5')
print("✅ Training complete! Model saved as 'fursense_model_v2.h5'") 