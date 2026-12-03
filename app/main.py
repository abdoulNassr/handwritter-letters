import numpy as np
from model import predict


with np.load("samples.npz") as samples:
    y = samples["y"]
    x = samples["X"]

for i in range(10):
    result = predict(x[i].reshape(1, 784))
    for letter, prob in result:
        print(f"{letter}: {prob:.1%}")
    print(f"True letter: {chr(65 + y[i])}")

