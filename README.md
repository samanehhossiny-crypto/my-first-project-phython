# my-first-project-phython
# Project: Dental Caries Detection using OPG Images and Transfer Learning
# Author: Samaneh
# Course: Artificial Intelligence

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Flatten

def build_transfer_learning_model():
    # بارگذاری مدل از پیش آموزش دیده VGG16 (بدون لایه های بالایی)
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # فریز کردن وزن های مدل پایه
    for layer in base_model.layers:
        layer.trainable = False
        
    # ساخت مدل جدید برای تشخیص پوسیدگی
    model = tf.keras.Sequential([
        base_model,
        Flatten(),
        Dense(256, activation='relu'),
        Dense(1, activation='sigmoid') # خروجی باینری: پوسیدگی دارد یا خیر
    ])
    
    return model
final edit
if __name__ == "__main__":
    print("Building Transfer Learning Model for Dental OPG...")
    model = build_transfer_learning_model()
    model.summary()
    print("Model built successfully!")
