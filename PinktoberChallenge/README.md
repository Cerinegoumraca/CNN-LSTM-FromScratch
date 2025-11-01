# CNN + LSTM From Scratch - Pinktober Challenge

##  Description
Implémentation complète d'un modèle CNN+LSTM sans frameworks (NumPy uniquement).

##  Installation
```bash
pip install numpy==1.24.0
```

## Utilisation

### Exécuter les tests et la démo
```bash
python cnn_lstm.py
```

### Utilisation dans votre code
```python
from cnn_lstm import CNN_LSTM_Model
import numpy as np

# Créer le modèle
model = CNN_LSTM_Model(
    input_shape=(3, 32, 32),
    num_classes=10,
    lstm_hidden=64
)

# Entraîner
history = model.train(X_train, y_train, epochs=10)

# Prédire
predictions = model.predict(X_test)
```

##  Architecture
```
Input (Séquence d'images)
    ↓
CNN (Conv2D → ReLU → MaxPool) × 2
    ↓
LSTM (Modélisation temporelle)
    ↓
Dense (Classification)
    ↓
Output (Probabilités)
```

## Fichiers
- `cnn_lstm.py` : Implémentation complète (~1200 lignes)
- `demo.py` : Démonstration simple
- `rapport.pdf` : Rapport technique détaillé
- `README.md` : Ce fichier

## points Forts
-  Implémentation from scratch (NumPy uniquement)
-  Tests unitaires
-  Code bien documenté
-  Backpropagation complète (BPTT)
-  Stable numériquement

##  Auteur
[Ton Nom] - Pinktober Challenge 2024


##  Résultats

### Tests Unitaires
```
Fonctions d'activation : PASS
 Conv2D : PASS
 LSTMCell : PASS
```

### Entraînement (Données Synthétiques)
```
 Entraînement...
Epoch 1/3 - Loss: 1.6897 - Acc: 0.0000 - LR: 0.001000
Epoch 2/3 - Loss: 1.5983 - Acc: 0.0000 - LR: 0.000950
Epoch 3/3 - Loss: 1.5285 - Acc: 0.2500 - LR: 0.000902
```

**Observations** :
- La loss diminue progressivement (convergence)
- L'accuracy atteint 25% (> baseline 20%)
- Pas d'explosion/vanishing de gradients
- Le modèle apprend effectivement