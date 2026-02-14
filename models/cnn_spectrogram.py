"""
CNN Architecture for Speech Emotion Recognition using Mel Spectrograms
Model: Enhanced 3-layer CNN with batch normalization, dropout, and L2 regularization
Input: 128x128x1 Mel Spectrogram
Output: 8-class emotion prediction (RAVDESS emotions)
Target Accuracy: 80%+
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard
import numpy as np


EMOTIONS = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgusted",
    7: "surprised"
}


def create_cnn_model(input_shape=(128, 128, 1), num_classes=8, learning_rate=0.001):
    """
    Enhanced CNN model for emotion classification on spectrograms.
    
    Architecture:
    - 3 convolutional blocks with batch normalization
    - MaxPooling and Dropout for regularization
    - Global Average Pooling
    - Dense layers with L2 regularization
    - Dropout for preventing overfitting
    
    Args:
        input_shape: Tuple of (height, width, channels) for spectrogram
        num_classes: Number of emotion classes (default 8 for RAVDESS)
        learning_rate: Adam optimizer learning rate
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Block 1: 32 filters
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_1'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_2'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2), strides=(2, 2), name='pool1'),
        layers.Dropout(0.25),
        
        # Block 2: 64 filters
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_1'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_2'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2), strides=(2, 2), name='pool2'),
        layers.Dropout(0.25),
        
        # Block 3: 128 filters
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_1'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_2'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2), strides=(2, 2), name='pool3'),
        layers.Dropout(0.3),
        
        # Global Average Pooling
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001), name='fc1'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001), name='fc2'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax', name='output')
    ], name='CNN_Spectrogram_Enhanced')
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model


def get_callbacks(log_dir='logs'):
    """Get training callbacks for monitoring and optimization."""
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        )
    ]


def get_emotion_label(prediction):
    """Get emotion label from model prediction."""
    emotion_idx = np.argmax(prediction)
    confidence = float(np.max(prediction))
    return EMOTIONS[emotion_idx], confidence
