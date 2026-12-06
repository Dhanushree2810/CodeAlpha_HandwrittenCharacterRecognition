import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np

# Load the EMNIST Letters dataset
(dataset_train, dataset_test), info = (
    tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True,
        with_info=True
    )
)

# Prepare the dataset
def preprocess(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.reshape(image, [28, 28, 1])

    # EMNIST labels range from 1 to 26
    label = label - 1

    return image, label

train_data = dataset_train.map(preprocess)
test_data = dataset_test.map(preprocess)

train_data = train_data.shuffle(10000).batch(128).prefetch(
    tf.data.AUTOTUNE
)
test_data = test_data.batch(128).prefetch(tf.data.AUTOTUNE)

# Create the CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(26, activation="softmax")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the model
model.fit(
    train_data,
    epochs=5,
    validation_data=test_data
)

# Save the trained model
model.save("handwritten_alphabet_model.keras")

print("Alphabet model trained and saved successfully!")