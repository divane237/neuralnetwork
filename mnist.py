from sklearn.datasets import fetch_openml
import numpy as np
import matplotlib.pyplot as plt


mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False,
    parser="liac-arff"
)

# print(mnist.keys())


X_original = mnist.data
y_original = mnist.target

X = X_original.T
y = y_original.reshape(1, y_original.shape[0]).astype(int)


print("X shape: ", X.shape)
print("y shape: ", y.shape)

Original_Image = X_original[2, :].reshape( X_original.shape[1], 1)


final_image = Original_Image.reshape(28, 28)


###
###     X_norm = (X - X_min) / (X_max - X-min) between 0 <= x <= 1
###


final_image_norm = (final_image - np.min(final_image)) / (np.max(final_image) - np.min(final_image))


plt.imshow(final_image_norm)


plt.show()