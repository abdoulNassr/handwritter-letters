import numpy as np

with np.load("model.npz") as params:
    W = params["W"]
    B = params["B"]

def softmax(z): 
    z = z-z.max(axis=1, keepdims=True)    
    exp_z = np.exp(z)
    probs = exp_z/exp_z.sum(axis=1, keepdims=True)
    return probs
    
def forward(x, w, b):
    z = x @ w + b
    return softmax(z)

def predict(x):
    probs = forward(x, W, B)[0]
    order = np.argsort(probs)[::-1]
    top3 = order[0:3]
    results = []
    for index in top3:
        results.append((chr(65 + index), float(probs[index])))
    return results