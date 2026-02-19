import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.datasets import mnist
from keras.models import Model

output_shape = (28, 28, 3)
(x_train, y_train), (x_test, y_test) = mnist.load_data()
def preprocess_input(array):
    array = array.astype("float32") / 255.0
    array = np.reshape(array, (len(array), 28, 28, 1))
    return array
def create_colored_output(images, labels):
    colored_images = np.zeros((len(images), 28, 28, 3), dtype="float32")
    red = [1.0, 0.0, 0.0]
    blue = [0.0, 0.0, 1.0]
    for i, label in enumerate(labels):
        mask = images[i] > 0
        if label % 2 == 0:  # PAR
            colored_images[i, mask] = red
        else:  # ÍMPAR
            colored_images[i, mask] = blue
    return colored_images
x_train_input = preprocess_input(x_train)
x_test_input = preprocess_input(x_test)

y_train_colored = create_colored_output(x_train, y_train)
y_test_colored = create_colored_output(x_test, y_test)

print("Shape dos dados de entrada (treino):", x_train_input.shape)
print("Shape dos dados de saída (treino):", y_train_colored.shape)

def display_original_vs_colored(original_gray, colored_rgb):
    n = 10
    indices = np.random.randint(len(original_gray), size=n)
    images_gray = original_gray[indices]
    images_rgb = colored_rgb[indices]

    plt.figure(figsize=(20, 4))
    plt.suptitle("Dados de Treinamento: Original (Em cima) vs. Alvo Colorido (Embaixo)")
    for i, (image_gray, image_rgb) in enumerate(zip(images_gray, images_rgb)):
        # Imagem original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(image_gray.reshape(28, 28), cmap="gray")
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        # Imagem colorida alvo
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(image_rgb)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()
display_original_vs_colored(x_train, y_train_colored)
input_layer = layers.Input(shape=(28, 28, 1))

x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(input_layer)
x = layers.MaxPooling2D((2, 2), padding="same")(x)
x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
x = layers.MaxPooling2D((2, 2), padding="same")(x)

x = layers.Conv2DTranspose(32, (3, 3), strides=2, activation="relu", padding="same")(x)
x = layers.Conv2DTranspose(32, (3, 3), strides=2, activation="relu", padding="same")(x)
output_layer = layers.Conv2D(3, (3, 3), activation="sigmoid", padding="same")(x)

autoencoder = Model(input_layer, output_layer)
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")
autoencoder.summary()

print("\nIniciando o treinamento do autoencoder...")
autoencoder.fit(
    x=x_train_input,
    y=y_train_colored,
    epochs=10, # aumente as epochs para melhores resultados
    batch_size=128,
    shuffle=True,
    validation_data=(x_test_input, y_test_colored),
)
print("\nGerando previsões com os dados de teste...")
predictions = autoencoder.predict(x_test_input)
def display_results(original, target, prediction):
    n = 10
    indices = np.random.randint(len(original), size=n)
    
    images_orig = original[indices]
    images_target = target[indices]
    images_pred = prediction[indices]

    plt.figure(figsize=(20, 6))
    plt.suptitle("Resultados: Original (Cima), Alvo (Meio), Previsto pelo Modelo (Baixo)")
    for i in range(n):
        # imagem original 
        ax = plt.subplot(3, n, i + 1)
        plt.imshow(images_orig[i].reshape(28, 28), cmap="gray")
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        # imagem alvo 
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(images_target[i])
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        
        # umagem prevista 
        ax = plt.subplot(3, n, i + 1 + 2*n)
        plt.imshow(images_pred[i])
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    plt.show()
display_results(x_test, y_test_colored, predictions)