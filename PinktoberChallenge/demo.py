"""
Démonstration simple du modèle CNN+LSTM
"""

from cnn_lstm import CNN_LSTM_Model
import numpy as np

# Configuration simple
batch_size = 4
seq_len = 3
img_shape = (3, 16, 16)
num_classes = 5

# Données
X = np.random.randn(batch_size, seq_len, *img_shape)
X = (X - X.mean()) / (X.std() + 1e-8)
y = np.eye(num_classes)[np.random.randint(0, num_classes, batch_size)]

# Modèle
print(" Création du modèle...")
model = CNN_LSTM_Model(img_shape, num_classes, lstm_hidden=32)

# Entraînement
print("\n Entraînement...")
history = model.train(X, y, epochs=3, learning_rate=0.001, batch_size=batch_size)

print("\n Terminé!")
print(f"Loss finale: {history['loss'][-1]:.4f}")
print(f"Accuracy finale: {history['accuracy'][-1]:.4f}")