import tensorflow as tf
from tensorflow.keras import layers, models, applications

# 1. Load and preprocess a subset of Cats vs Dogs (simulated with random data for demo)
# In a real lab, you would use: tf.keras.utils.image_dataset_from_directory
img_shape = (160, 160, 3)
x_train = tf.random.normal((100, 160, 160, 3))
y_train = tf.random.uniform((100,), maxval=2, dtype=tf.int32)

# 2. Load Pretrained Model (MobileNetV2) without the top classification layer
base_model = applications.MobileNetV2(input_shape=img_shape, include_top=False, weights='imagenet')

# Scenario A: Frozen Layers (Feature Extraction)
base_model.trainable = False [cite: 11]

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation='sigmoid') # Binary classification: Cat or Dog
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
print("--- Training with Frozen Layers ---")
model.fit(x_train, y_train, epochs=2)

# Scenario B: Partial Fine-Tuning
# Unfreeze the base model and freeze all but the last few layers
base_model.trainable = True [cite: 11]
for layer in base_model.layers[:-20]: # Freeze all layers except the last 20
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), # Lower learning rate for fine-tuning
              loss='binary_crossentropy', 
              metrics=['accuracy'])

print("\n--- Training with Partial Fine-Tuning ---")
model.fit(x_train, y_train, epochs=2)