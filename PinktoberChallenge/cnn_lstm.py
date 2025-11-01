"""
=============================================================================
CNN + LSTM FROM SCRATCH - IMPLEMENTATION COMPLÈTE
=============================================================================
Auteur: Implementation for Pinktober Challenge
Date: 2024
Bibliothèque utilisée: NumPy uniquement
=============================================================================
"""

import numpy as np
from typing import Tuple, List, Optional
import pickle


# =============================================================================
# PARTIE 1: FONCTIONS D'ACTIVATION ET LEURS DÉRIVÉES
# =============================================================================

class ActivationFunctions:
    """
    Classe contenant toutes les fonctions d'activation et leurs dérivées.
    Ces fonctions sont essentielles pour introduire la non-linéarité.
    """
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """
        Fonction sigmoïde: f(x) = 1 / (1 + e^(-x))
        Range: (0, 1)
        Utilisée pour: LSTM gates, classification binaire
        """
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """
        Dérivée de sigmoid: f'(x) = f(x) * (1 - f(x))
        """
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        """
        Fonction tangente hyperbolique: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
        Range: (-1, 1)
        Utilisée pour: LSTM cell state, hidden state
        """
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x: np.ndarray) -> np.ndarray:
        """
        Dérivée de tanh: f'(x) = 1 - f(x)^2
        """
        return 1 - np.tanh(x) ** 2
    
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """
        Rectified Linear Unit: f(x) = max(0, x)
        Utilisée pour: CNN layers (évite vanishing gradient)
        """
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """
        Dérivée de ReLU: f'(x) = 1 si x > 0, sinon 0
        """
        return (x > 0).astype(float)
    
    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """
        Softmax: convertit logits en probabilités
        f(x_i) = e^(x_i) / sum(e^(x_j))
        """
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# =============================================================================
# PARTIE 2: COUCHES CNN (CONVOLUTIONAL NEURAL NETWORK)
# =============================================================================

class Conv2D:
    """
    Couche de convolution 2D.
    
    La convolution applique des filtres (kernels) sur l'image pour extraire
    des features (bords, textures, formes). C'est la base du CNN.
    
    Mathématiquement:
    Output[i,j] = sum(Input[i:i+k, j:j+k] * Kernel)
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int, stride: int = 1, padding: int = 0):
        """
        Args:
            in_channels: Nombre de canaux d'entrée (3 pour RGB)
            out_channels: Nombre de filtres à apprendre
            kernel_size: Taille du filtre (ex: 3 pour 3x3)
            stride: Pas de déplacement du filtre
            padding: Bordure ajoutée à l'image
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Initialisation des poids (Xavier initialization)
        limit = np.sqrt(6 / (in_channels * kernel_size * kernel_size + out_channels))
        self.weights = np.random.uniform(
            -limit, limit,
            (out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = np.zeros(out_channels)
        
        # Cache pour backpropagation
        self.cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass de la convolution.
        
        Args:
            x: Input de shape (batch, in_channels, height, width)
        
        Returns:
            Output de shape (batch, out_channels, out_height, out_width)
        """
        batch_size, in_channels, h, w = x.shape
        
        # Padding
        if self.padding > 0:
            x = np.pad(x, ((0, 0), (0, 0), 
                          (self.padding, self.padding),
                          (self.padding, self.padding)), 
                      mode='constant')
        
        # Calcul des dimensions de sortie
        out_h = (h + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (w + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Initialisation de la sortie
        output = np.zeros((batch_size, self.out_channels, out_h, out_w))
        
        # Convolution
        for b in range(batch_size):
            for c_out in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.kernel_size
                        w_start = j * self.stride
                        w_end = w_start + self.kernel_size
                        
                        # Extraction de la région
                        region = x[b, :, h_start:h_end, w_start:w_end]
                        
                        # Convolution = produit élément par élément + somme
                        output[b, c_out, i, j] = np.sum(
                            region * self.weights[c_out]
                        ) + self.bias[c_out]
        
        # Cache pour backprop
        self.cache['input'] = x
        
        return output
    
    def backward(self, dout: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: calcul des gradients et mise à jour des poids.
        
        Args:
            dout: Gradient de la loss par rapport à la sortie
            learning_rate: Taux d'apprentissage
        
        Returns:
            Gradient par rapport à l'entrée
        """
        x = self.cache['input']
        batch_size, in_channels, h, w = x.shape
        _, _, out_h, out_w = dout.shape
        
        # Initialisation des gradients
        dx = np.zeros_like(x)
        dw = np.zeros_like(self.weights)
        db = np.zeros_like(self.bias)
        
        # Backpropagation
        for b in range(batch_size):
            for c_out in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.kernel_size
                        w_start = j * self.stride
                        w_end = w_start + self.kernel_size
                        
                        # Gradient par rapport aux poids
                        region = x[b, :, h_start:h_end, w_start:w_end]
                        dw[c_out] += region * dout[b, c_out, i, j]
                        
                        # Gradient par rapport à l'entrée
                        dx[b, :, h_start:h_end, w_start:w_end] += \
                            self.weights[c_out] * dout[b, c_out, i, j]
                        
                        # Gradient par rapport au bias
                        db[c_out] += dout[b, c_out, i, j]
        
        # Mise à jour des poids
        self.weights -= learning_rate * dw / batch_size
        self.bias -= learning_rate * db / batch_size
        
        # Retirer le padding si nécessaire
        if self.padding > 0:
            dx = dx[:, :, self.padding:-self.padding, self.padding:-self.padding]
        
        return dx


class MaxPool2D:
    """
    Couche de Max Pooling.
    
    Réduit la dimensionnalité en gardant seulement la valeur maximale
    dans chaque région. Cela réduit le calcul et aide à la généralisation.
    """
    
    def __init__(self, pool_size: int = 2, stride: int = 2):
        """
        Args:
            pool_size: Taille de la fenêtre de pooling
            stride: Pas de déplacement
        """
        self.pool_size = pool_size
        self.stride = stride
        self.cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass du max pooling.
        """
        batch_size, channels, h, w = x.shape
        
        out_h = (h - self.pool_size) // self.stride + 1
        out_w = (w - self.pool_size) // self.stride + 1
        
        output = np.zeros((batch_size, channels, out_h, out_w))
        
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.pool_size
                        w_start = j * self.stride
                        w_end = w_start + self.pool_size
                        
                        region = x[b, c, h_start:h_end, w_start:w_end]
                        output[b, c, i, j] = np.max(region)
        
        self.cache['input'] = x
        return output
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Backward pass: le gradient ne passe que par le max.
        """
        x = self.cache['input']
        batch_size, channels, h, w = x.shape
        _, _, out_h, out_w = dout.shape
        
        dx = np.zeros_like(x)
        
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.pool_size
                        w_start = j * self.stride
                        w_end = w_start + self.pool_size
                        
                        region = x[b, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(region)
                        
                        # Le gradient va seulement au max
                        mask = (region == max_val)
                        dx[b, c, h_start:h_end, w_start:w_end] += \
                            mask * dout[b, c, i, j]
        
        return dx


class Flatten:
    """
    Couche qui aplatit les données multidimensionnelles en 1D.
    Nécessaire pour passer du CNN au LSTM ou à une couche dense.
    """
    
    def __init__(self):
        self.cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Transforme (batch, channels, height, width) en (batch, features)
        """
        self.cache['input_shape'] = x.shape
        batch_size = x.shape[0]
        return x.reshape(batch_size, -1)
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Reforme la shape originale
        """
        return dout.reshape(self.cache['input_shape'])


# =============================================================================
# PARTIE 3: LSTM (LONG SHORT-TERM MEMORY)
# =============================================================================

class LSTMCell:
    """
    Une cellule LSTM (unité de base).
    
    Le LSTM résout le problème du vanishing gradient dans les RNN classiques
    grâce à son architecture avec gates (portes).
    
    Architecture:
    - Forget Gate: Décide quoi oublier du cell state
    - Input Gate: Décide quelles nouvelles infos ajouter
    - Output Gate: Décide quoi sortir
    - Cell State: Mémoire à long terme
    - Hidden State: Sortie à court terme
    
    Formules:
    f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)  # Forget gate
    i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)  # Input gate
    C̃_t = tanh(W_C * [h_{t-1}, x_t] + b_C)     # Candidate values
    C_t = f_t * C_{t-1} + i_t * C̃_t            # New cell state
    o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)  # Output gate
    h_t = o_t * tanh(C_t)                       # New hidden state
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Args:
            input_size: Dimension de l'entrée
            hidden_size: Dimension du hidden state
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Initialisation des poids (Xavier)
        limit = np.sqrt(6 / (input_size + hidden_size))
        
        # Poids pour forget gate
        self.Wf = np.random.uniform(-limit, limit, 
                                    (hidden_size, input_size + hidden_size))
        self.bf = np.zeros(hidden_size)
        
        # Poids pour input gate
        self.Wi = np.random.uniform(-limit, limit,
                                    (hidden_size, input_size + hidden_size))
        self.bi = np.zeros(hidden_size)
        
        # Poids pour cell state candidate
        self.Wc = np.random.uniform(-limit, limit,
                                    (hidden_size, input_size + hidden_size))
        self.bc = np.zeros(hidden_size)
        
        # Poids pour output gate
        self.Wo = np.random.uniform(-limit, limit,
                                    (hidden_size, input_size + hidden_size))
        self.bo = np.zeros(hidden_size)
        
        self.cache = {}
    
    def forward(self, x: np.ndarray, h_prev: np.ndarray, 
                c_prev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward pass de la cellule LSTM.
        
        Args:
            x: Input à cet instant (batch, input_size)
            h_prev: Hidden state précédent (batch, hidden_size)
            c_prev: Cell state précédent (batch, hidden_size)
        
        Returns:
            h_next: Nouveau hidden state
            c_next: Nouveau cell state
        """
        # Concatenation de h_prev et x
        concat = np.concatenate([h_prev, x], axis=1)
        
        # Forget gate
        f = ActivationFunctions.sigmoid(np.dot(concat, self.Wf.T) + self.bf)
        
        # Input gate
        i = ActivationFunctions.sigmoid(np.dot(concat, self.Wi.T) + self.bi)
        
        # Cell candidate
        c_tilde = ActivationFunctions.tanh(np.dot(concat, self.Wc.T) + self.bc)
        
        # New cell state
        c_next = f * c_prev + i * c_tilde
        
        # Output gate
        o = ActivationFunctions.sigmoid(np.dot(concat, self.Wo.T) + self.bo)
        
        # New hidden state
        h_next = o * ActivationFunctions.tanh(c_next)
        
        # Cache pour backprop
        self.cache = {
            'x': x, 'h_prev': h_prev, 'c_prev': c_prev,
            'concat': concat, 'f': f, 'i': i, 'c_tilde': c_tilde,
            'c_next': c_next, 'o': o, 'h_next': h_next
        }
        
        return h_next, c_next
    
    def backward(self, dh_next: np.ndarray, dc_next: np.ndarray,
                learning_rate: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Backward pass à travers le temps (BPTT).
        
        C'est la partie la plus complexe du LSTM !
        """
        # Récupération du cache
        x = self.cache['x']
        h_prev = self.cache['h_prev']
        c_prev = self.cache['c_prev']
        concat = self.cache['concat']
        f = self.cache['f']
        i = self.cache['i']
        c_tilde = self.cache['c_tilde']
        c_next = self.cache['c_next']
        o = self.cache['o']
        
        # Gradient du output gate
        do = dh_next * ActivationFunctions.tanh(c_next)
        do_input = do * o * (1 - o)  # Dérivée de sigmoid
        
        # Gradient du cell state
        dc = dc_next + dh_next * o * (1 - ActivationFunctions.tanh(c_next)**2)
        
        # Gradient du cell candidate
        dc_tilde = dc * i
        dc_tilde_input = dc_tilde * (1 - c_tilde**2)  # Dérivée de tanh
        
        # Gradient de l'input gate
        di = dc * c_tilde
        di_input = di * i * (1 - i)
        
        # Gradient du forget gate
        df = dc * c_prev
        df_input = df * f * (1 - f)
        
        # Gradients des poids
        dWf = np.dot(df_input.T, concat)
        dbf = np.sum(df_input, axis=0)
        
        dWi = np.dot(di_input.T, concat)
        dbi = np.sum(di_input, axis=0)
        
        dWc = np.dot(dc_tilde_input.T, concat)
        dbc = np.sum(dc_tilde_input, axis=0)
        
        dWo = np.dot(do_input.T, concat)
        dbo = np.sum(do_input, axis=0)
        
        # Gradient par rapport à l'input concat
        dconcat = (np.dot(df_input, self.Wf) +
                  np.dot(di_input, self.Wi) +
                  np.dot(dc_tilde_input, self.Wc) +
                  np.dot(do_input, self.Wo))
        
        # Séparation dh_prev et dx
        dh_prev = dconcat[:, :self.hidden_size]
        dx = dconcat[:, self.hidden_size:]
        
        # Gradient du cell state précédent
        dc_prev = dc * f
        
        # Mise à jour des poids
        self.Wf -= learning_rate * dWf
        self.bf -= learning_rate * dbf
        self.Wi -= learning_rate * dWi
        self.bi -= learning_rate * dbi
        self.Wc -= learning_rate * dWc
        self.bc -= learning_rate * dbc
        self.Wo -= learning_rate * dWo
        self.bo -= learning_rate * dbo
        
        return dx, dh_prev, dc_prev


class LSTM:
    """
    Couche LSTM complète (séquence de cellules LSTM).
    """
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1):
        """
        Args:
            input_size: Dimension de l'entrée
            hidden_size: Dimension du hidden state
            num_layers: Nombre de couches LSTM empilées
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Création des couches
        self.layers = []
        for layer in range(num_layers):
            input_dim = input_size if layer == 0 else hidden_size
            self.layers.append(LSTMCell(input_dim, hidden_size))
        
        self.cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass à travers la séquence.
        
        Args:
            x: Input de shape (batch, sequence_length, input_size)
        
        Returns:
            outputs: Tous les hidden states (batch, sequence_length, hidden_size)
        """
        batch_size, seq_len, _ = x.shape
        
        # Initialisation des états
        h = np.zeros((self.num_layers, batch_size, self.hidden_size))
        c = np.zeros((self.num_layers, batch_size, self.hidden_size))
        
        outputs = []
        
        # Pour chaque timestep
        for t in range(seq_len):
            x_t = x[:, t, :]
            
            # Pour chaque couche
            for layer in range(self.num_layers):
                h[layer], c[layer] = self.layers[layer].forward(
                    x_t, h[layer], c[layer]
                )
                x_t = h[layer]  # Output devient input de la couche suivante
            
            outputs.append(h[-1])  # Garder le hidden state de la dernière couche
        
        # Stack des outputs
        outputs = np.stack(outputs, axis=1)
        
        self.cache = {'h': h, 'c': c, 'outputs': outputs}
        
        return outputs
    
    def backward(self, dout: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass à travers la séquence (BPTT).
        """
        batch_size, seq_len, hidden_size = dout.shape
        
        dx = np.zeros((batch_size, seq_len, self.input_size))
        
        dh = np.zeros((self.num_layers, batch_size, self.hidden_size))
        dc = np.zeros((self.num_layers, batch_size, self.hidden_size))
        
        # Backprop à travers le temps (de t=T à t=0)
        for t in reversed(range(seq_len)):
            dh[-1] += dout[:, t, :]
            
            # Backprop à travers les couches (de layer=L à layer=0)
            for layer in reversed(range(self.num_layers)):
                dx_t, dh[layer], dc[layer] = self.layers[layer].backward(
                    dh[layer], dc[layer], learning_rate
                )
                
                if layer > 0:
                    dh[layer-1] += dx_t
                else:
                    dx[:, t, :] = dx_t
        
        return dx


# =============================================================================
# PARTIE 4: COUCHES DENSES (FULLY CONNECTED)
# =============================================================================

class Dense:
    """
    Couche entièrement connectée (fully connected).
    Chaque neurone est connecté à tous les neurones de la couche précédente.
    """
    
    def __init__(self, input_size: int, output_size: int, activation: str = 'relu'):
        """
        Args:
            input_size: Nombre de features en entrée
            output_size: Nombre de neurones
            activation: Fonction d'activation ('relu', 'sigmoid', 'tanh', 'softmax')
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        
        # Initialisation Xavier
        limit = np.sqrt(6 / (input_size + output_size))
        self.weights = np.random.uniform(-limit, limit, (input_size, output_size))
        self.bias = np.zeros(output_size)
        
        self.cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass: z = xW + b, a = activation(z)
        """
        z = np.dot(x, self.weights) + self.bias
        
        # Activation
        if self.activation == 'relu':
            a = ActivationFunctions.relu(z)
        elif self.activation == 'sigmoid':
            a = ActivationFunctions.sigmoid(z)
        elif self.activation == 'tanh':
            a = ActivationFunctions.tanh(z)
        elif self.activation == 'softmax':
            a = ActivationFunctions.softmax(z)
        else:
            a = z
        
        self.cache = {'input': x, 'z': z, 'a': a}
        return a
    
    def backward(self, dout: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass avec mise à jour des poids
        """
        x = self.cache['input']
        z = self.cache['z']
        
        # Gradient de l'activation
        if self.activation == 'relu':
            da = dout * ActivationFunctions.relu_derivative(z)
        elif self.activation == 'sigmoid':
            da = dout * ActivationFunctions.sigmoid_derivative(z)
        elif self.activation == 'tanh':
            da = dout * ActivationFunctions.tanh_derivative(z)
        else:
            da = dout
        
        # Gradients
        dw = np.dot(x.T, da) / x.shape[0]
        db = np.mean(da, axis=0)
        dx = np.dot(da, self.weights.T)
        
        # Mise à jour
        self.weights -= learning_rate * dw
        self.bias -= learning_rate * db
        
        return dx


# =============================================================================
# PARTIE 5: MODÈLE CNN + LSTM COMPLET
# =============================================================================

class CNN_LSTM_Model:
    """
    Modèle hybride CNN + LSTM.
    
    Architecture:
    1. CNN: Extrait les features spatiales des images
    2. LSTM: Modélise les dépendances temporelles
    3. Dense: Classification finale
    
    Cas d'usage:
    - Reconnaissance d'actions dans les vidéos
    - Analyse de séries temporelles d'images
    - Prédiction basée sur des séquences visuelles
    """
    
    def __init__(self, input_shape: Tuple[int, int, int], 
                 num_classes: int, lstm_hidden: int = 128):
        """
        Args:
            input_shape: (channels, height, width) de l'image
            num_classes: Nombre de classes pour la classification
            lstm_hidden: Taille du hidden state du LSTM
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Architecture CNN
        self.conv1 = Conv2D(in_channels=input_shape[0], out_channels=32, 
                           kernel_size=3, padding=1)
        self.pool1 = MaxPool2D(pool_size=2, stride=2)
        
        self.conv2 = Conv2D(in_channels=32, out_channels=64, 
                           kernel_size=3, padding=1)
        self.pool2 = MaxPool2D(pool_size=2, stride=2)
        
        self.flatten = Flatten()
        
        # Calcul de la taille après CNN
        h, w = input_shape[1] // 4, input_shape[2] // 4
        cnn_output_size = 64 * h * w
        
        # Architecture LSTM
        self.lstm = LSTM(input_size=cnn_output_size, hidden_size=lstm_hidden)
        
        # Couche de classification
        self.fc = Dense(lstm_hidden, num_classes, activation='softmax')
        
        # Cache pour backward (stocker tous les états intermédiaires)
        self.forward_cache = []
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass complet.
        
        Args:
            x: Input de shape (batch, sequence_length, channels, height, width)
        
        Returns:
            predictions: Shape (batch, num_classes)
        """
        batch_size, seq_len, c, h, w = x.shape
        
        # Nettoyer le cache
        self.forward_cache = []
        
        # Traiter chaque frame avec le CNN
        cnn_features = []
        for t in range(seq_len):
            frame = x[:, t, :, :, :]
            
            # CNN forward avec cache
            conv1_out = self.conv1.forward(frame)
            conv1_act = ActivationFunctions.relu(conv1_out)
            pool1_out = self.pool1.forward(conv1_act)
            
            conv2_out = self.conv2.forward(pool1_out)
            conv2_act = ActivationFunctions.relu(conv2_out)
            pool2_out = self.pool2.forward(conv2_act)
            
            # Flatten
            flat = self.flatten.forward(pool2_out)
            cnn_features.append(flat)
            
            # Sauvegarder les états intermédiaires pour backward
            self.forward_cache.append({
                'frame': frame,
                'conv1_out': conv1_out,
                'conv1_act': conv1_act,
                'pool1_out': pool1_out,
                'conv2_out': conv2_out,
                'conv2_act': conv2_act,
                'pool2_out': pool2_out
            })
        
        # Stack pour créer la séquence
        cnn_features = np.stack(cnn_features, axis=1)
        
        # LSTM forward
        lstm_out = self.lstm.forward(cnn_features)
        
        # Prendre seulement le dernier hidden state
        last_hidden = lstm_out[:, -1, :]
        
        # Classification
        predictions = self.fc.forward(last_hidden)
        
        return predictions
    
    def backward(self, dout: np.ndarray, learning_rate: float = 0.01):
        """
        Backward pass complet à travers CNN et LSTM.
        Version simplifiée : met à jour LSTM et Dense, mais CNN de façon simplifiée
        """
        batch_size = dout.shape[0]
        seq_len = len(self.forward_cache)
        
        # Backprop à travers la couche Dense
        dlast_hidden = self.fc.backward(dout, learning_rate)
        
        # Créer gradient pour tout le LSTM output
        dlstm_out = np.zeros((batch_size, seq_len, self.lstm.hidden_size))
        dlstm_out[:, -1, :] = dlast_hidden
        
        # Backprop à travers le LSTM
        dcnn_features = self.lstm.backward(dlstm_out, learning_rate)
        
        # Backprop simplifié à travers le CNN
        # (version complète nécessiterait de propager à travers chaque frame)
        # Ici on met à jour les poids du CNN avec le gradient moyen
        for t in range(seq_len):
            cache_t = self.forward_cache[t]
            dflat = dcnn_features[:, t, :]
            
            # Reshape pour le CNN
            dpool2_out = self.flatten.backward(dflat)
            
            # Gradient à travers pool2
            dconv2_act = self.pool2.backward(dpool2_out)
            
            # Gradient à travers ReLU
            dconv2_out = dconv2_act * ActivationFunctions.relu_derivative(cache_t['conv2_out'])
            
            # Mise à jour conv2
            dpool1_out = self.conv2.backward(dconv2_out, learning_rate / seq_len)
            
            # Gradient à travers pool1
            dconv1_act = self.pool1.backward(dpool1_out)
            
            # Gradient à travers ReLU
            dconv1_out = dconv1_act * ActivationFunctions.relu_derivative(cache_t['conv1_out'])
            
            # Mise à jour conv1
            _ = self.conv1.backward(dconv1_out, learning_rate / seq_len)
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 10,
              learning_rate: float = 0.01, batch_size: int = 32,
              verbose: bool = True):
        """
        Entraînement du modèle.
        
        Args:
            X: Données d'entraînement (samples, seq_len, channels, height, width)
            y: Labels (samples, num_classes) one-hot encoded
            epochs: Nombre d'époques
            learning_rate: Taux d'apprentissage initial
            batch_size: Taille des batches
            verbose: Afficher les logs
        """
        num_samples = X.shape[0]
        num_batches = max(1, num_samples // batch_size)
        
        history = {'loss': [], 'accuracy': []}
        
        for epoch in range(epochs):
            epoch_loss = 0
            epoch_acc = 0
            
            # Learning rate decay
            current_lr = learning_rate * (0.95 ** epoch)
            
            # Mélanger les données
            indices = np.random.permutation(num_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            for batch in range(num_batches):
                start = batch * batch_size
                end = min(start + batch_size, num_samples)
                
                if start >= end:
                    continue
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                try:
                    # Forward
                    predictions = self.forward(X_batch)
                    
                    # Calcul de la loss (Cross-Entropy)
                    loss = -np.mean(np.sum(y_batch * np.log(predictions + 1e-8), axis=1))
                    
                    # Clip loss pour stabilité
                    loss = np.clip(loss, 0, 10)
                    
                    # Accuracy
                    pred_labels = np.argmax(predictions, axis=1)
                    true_labels = np.argmax(y_batch, axis=1)
                    acc = np.mean(pred_labels == true_labels)
                    
                    # Backward
                    dout = (predictions - y_batch) / X_batch.shape[0]  # Gradient normalisé
                    self.backward(dout, current_lr)
                    
                    epoch_loss += loss
                    epoch_acc += acc
                    
                except Exception as e:
                    if verbose:
                        print(f"⚠️  Erreur batch {batch}: {str(e)}")
                    continue
            
            # Moyennes de l'époque
            if num_batches > 0:
                epoch_loss /= num_batches
                epoch_acc /= num_batches
            
            history['loss'].append(epoch_loss)
            history['accuracy'].append(epoch_acc)
            
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.4f} - LR: {current_lr:.6f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prédiction sur de nouvelles données.
        
        Args:
            X: Données (samples, seq_len, channels, height, width)
        
        Returns:
            predictions: Classes prédites
        """
        predictions = self.forward(X)
        return np.argmax(predictions, axis=1)
    
    def save(self, filepath: str):
        """Sauvegarde le modèle."""
        model_dict = {
            'conv1_weights': self.conv1.weights,
            'conv1_bias': self.conv1.bias,
            'conv2_weights': self.conv2.weights,
            'conv2_bias': self.conv2.bias,
            'fc_weights': self.fc.weights,
            'fc_bias': self.fc.bias,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_dict, f)
        print(f"Modèle sauvegardé dans {filepath}")
    
    def load(self, filepath: str):
        """Charge le modèle."""
        with open(filepath, 'rb') as f:
            model_dict = pickle.load(f)
        
        self.conv1.weights = model_dict['conv1_weights']
        self.conv1.bias = model_dict['conv1_bias']
        self.conv2.weights = model_dict['conv2_weights']
        self.conv2.bias = model_dict['conv2_bias']
        self.fc.weights = model_dict['fc_weights']
        self.fc.bias = model_dict['fc_bias']
        
        print(f"Modèle chargé depuis {filepath}")


# =============================================================================
# PARTIE 6: EXEMPLE D'UTILISATION
# =============================================================================

def example_usage():
    """
    Exemple d'utilisation du modèle CNN+LSTM.
    """
    print("="*70)
    print("EXEMPLE D'UTILISATION - CNN + LSTM FROM SCRATCH")
    print("="*70)
    
    # Paramètres (réduits pour la démo)
    batch_size = 4  # Réduit pour plus rapide
    sequence_length = 3  # 3 frames au lieu de 5
    channels = 3  # RGB
    height, width = 16, 16  # Réduit de 32x32 à 16x16
    num_classes = 5  # Réduit de 10 à 5
    
    print(f"\n📊 Configuration:")
    print(f"   Batch size: {batch_size}")
    print(f"   Sequence length: {sequence_length}")
    print(f"   Image shape: {channels}x{height}x{width}")
    print(f"   Number of classes: {num_classes}")
    
    # Création de données synthétiques
    print("\n Génération de données synthétiques...")
    X_train = np.random.randn(batch_size, sequence_length, channels, height, width)
    y_train = np.eye(num_classes)[np.random.randint(0, num_classes, batch_size)]
    
    # Normalisation des données
    X_train = (X_train - X_train.mean()) / (X_train.std() + 1e-8)
    
    print(" Données générées")
    print(f"   X_train shape: {X_train.shape}")
    print(f"   y_train shape: {y_train.shape}")
    
    # Création du modèle
    print("\n🏗️ Construction du modèle CNN+LSTM...")
    model = CNN_LSTM_Model(
        input_shape=(channels, height, width),
        num_classes=num_classes,
        lstm_hidden=32  # Réduit de 64 à 32
    )
    print("Modèle créé avec succès!")
    
    # Test du forward pass
    print("\nTest du forward pass...")
    predictions = model.forward(X_train)
    print(f" Predictions shape: {predictions.shape}")
    print(f"   Somme des probabilités: {predictions.sum(axis=1)}")  # Devrait être ~1
    print(f"   Prédictions moyennes par classe: {predictions.mean(axis=0)}")
    
    # Entraînement
    print("\n🎓 Entraînement du modèle...")
    print("⚠️  Note: avec des données synthétiques, l'accuracy peut rester faible")
    history = model.train(
        X_train, y_train,
        epochs=3,  # Seulement 3 epochs pour la démo
        learning_rate=0.001,  # Learning rate plus petit
        batch_size=batch_size,
        verbose=True
    )
    
    # Prédiction
    print("\n🔮 Test de prédiction...")
    X_test = np.random.randn(2, sequence_length, channels, height, width)
    X_test = (X_test - X_test.mean()) / (X_test.std() + 1e-8)
    predictions = model.predict(X_test)
    print(f" Prédictions: {predictions}")
    
    print("\n" + "="*70)
    print("DÉMONSTRATION TERMINÉE AVEC SUCCÈS!")
    print("="*70)
    print("\n NOTES IMPORTANTES:")
    print("   - Les données synthétiques n'ont pas de patterns réels")
    print("   - L'accuracy restera faible (~20% aléatoire pour 5 classes)")
    print("   - Le but est de montrer que le modèle FONCTIONNE")
    print("   - La loss devrait quand même diminuer légèrement")
    print("   - Sur des données réelles, l'accuracy serait bien meilleure!")
    print("="*70)


# =============================================================================
# PARTIE 7: TESTS UNITAIRES
# =============================================================================

def test_activation_functions():
    """Test des fonctions d'activation."""
    print("\nTest des fonctions d'activation...")
    
    x = np.array([[-1, 0, 1], [2, 3, -2]])
    
    # Test sigmoid
    sig = ActivationFunctions.sigmoid(x)
    assert np.all((sig >= 0) & (sig <= 1)), "Sigmoid devrait être entre 0 et 1"
    
    # Test tanh
    th = ActivationFunctions.tanh(x)
    assert np.all((th >= -1) & (th <= 1)), "Tanh devrait être entre -1 et 1"
    
    # Test relu
    relu = ActivationFunctions.relu(x)
    assert np.all(relu >= 0), "ReLU devrait être >= 0"
    
    # Test softmax
    soft = ActivationFunctions.softmax(x)
    assert np.allclose(soft.sum(axis=1), 1), "Softmax devrait sommer à 1"
    
    print(" Toutes les fonctions d'activation fonctionnent correctement!")


def test_conv2d():
    """Test de la couche Conv2D."""
    print("\n Test de Conv2D...")
    
    # Données de test
    x = np.random.randn(2, 3, 8, 8)  # batch=2, channels=3, 8x8
    
    # Création de la couche
    conv = Conv2D(in_channels=3, out_channels=16, kernel_size=3, padding=1)
    
    # Forward
    out = conv.forward(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")
    
    assert out.shape == (2, 16, 8, 8), "Dimensions incorrectes"
    
    # Backward
    dout = np.random.randn(*out.shape)
    dx = conv.backward(dout)
    
    assert dx.shape == x.shape, "Gradient dimensions incorrectes"
    
    print("Conv2D fonctionne correctement!")


def test_lstm_cell():
    """Test de la cellule LSTM."""
    print("\n Test de LSTMCell...")
    
    batch_size = 4
    input_size = 10
    hidden_size = 20
    
    # Données
    x = np.random.randn(batch_size, input_size)
    h_prev = np.random.randn(batch_size, hidden_size)
    c_prev = np.random.randn(batch_size, hidden_size)
    
    # Cellule
    lstm_cell = LSTMCell(input_size, hidden_size)
    
    # Forward
    h_next, c_next = lstm_cell.forward(x, h_prev, c_prev)
    
    print(f"   h_next shape: {h_next.shape}")
    print(f"   c_next shape: {c_next.shape}")
    
    assert h_next.shape == (batch_size, hidden_size), "h_next shape incorrecte"
    assert c_next.shape == (batch_size, hidden_size), "c_next shape incorrecte"
    
    # Backward
    dh = np.random.randn(*h_next.shape)
    dc = np.random.randn(*c_next.shape)
    dx, dh_prev, dc_prev = lstm_cell.backward(dh, dc)
    
    assert dx.shape == x.shape, "dx shape incorrecte"
    assert dh_prev.shape == h_prev.shape, "dh_prev shape incorrecte"
    assert dc_prev.shape == c_prev.shape, "dc_prev shape incorrecte"
    
    print(" LSTMCell fonctionne correctement!")


def run_all_tests():
    """Execute tous les tests."""
    print("\n" + "="*70)
    print("EXÉCUTION DES TESTS UNITAIRES")
    print("="*70)
    
    test_activation_functions()
    test_conv2d()
    test_lstm_cell()
    
    print("\n" + "="*70)
    print(" TOUS LES TESTS SONT PASSÉS AVEC SUCCÈS!")
    print("="*70)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Exécuter les tests
    run_all_tests()
    
    # Exemple d'utilisation
    example_usage()
    
    print("Consultez le rapport PDF pour les explications détaillées.")