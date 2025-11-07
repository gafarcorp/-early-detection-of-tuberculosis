import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Define constants
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

def load_data(data_dir):
    images = []
    labels = []
    for category in os.listdir(data_dir):
        category_path = os.path.join(data_dir, category)
        if not os.path.isdir(category_path):
            continue
        for img_name in os.listdir(category_path)[:100]:  # Limit to 100 images per category for speed
            img_path = os.path.join(category_path, img_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, IMAGE_SIZE)
                    images.append(img)
                    labels.append(category)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    if not images:
        raise ValueError("No images loaded. Please check the dataset path and contents.")
    images = np.array(images).reshape(-1, IMAGE_SIZE[0], IMAGE_SIZE[1], 1)
    images = images / 255.0
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    labels = to_categorical(labels)
    return train_test_split(images, labels, test_size=0.2, random_state=42)

def create_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    try:
        X_train, X_test, y_train, y_test = load_data('dataset')
        print("Data loaded successfully.")
    except ValueError as e:
        print(e)
        return

    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 1)
    num_classes = y_train.shape[1]
    model = create_model(input_shape, num_classes)
    print("Model created successfully.")

    # Set up augmentation and early stopping
    datagen = ImageDataGenerator(
        rotation_range=5,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05,
        horizontal_flip=True
    )
    train_gen = datagen.flow(X_train, y_train, batch_size=BATCH_SIZE, shuffle=True)

    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    print("Starting model training with augmentation and early stopping...")
    model.fit(train_gen, epochs=EPOCHS, validation_data=(X_test, y_test), callbacks=[early_stop])
    print("Model training completed.")

    print("Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f'Test Accuracy: {accuracy * 100:.2f}%')

    print("Saving model...")
    model.save('tuberculosis_model.h5')
    print("Model saved successfully as tuberculosis_model.h5")

if __name__ == '__main__':
    main()