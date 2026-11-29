# guess.py
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw
import numpy as np

w = np.load('model.npz')
W1, b1 = w['W1'], w['b1']
W2, b2 = w['W2'], w['b2']
W3, b3 = w['W3'], w['b3']

def relu(x): return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def preprocess(image):
    """Crop to bounding box, scale to 20x20, center by center-of-mass in 28x28.
       This is exactly how MNIST was built."""
    arr = 255 - np.array(image)          # strokes become bright (>0)
    ys, xs = np.where(arr > 20)
    if len(xs) == 0:
        return None
    crop = arr[ys.min():ys.max()+1, xs.min():xs.max()+1]

    h, wc = crop.shape
    scale = 20.0 / max(h, wc)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(wc * scale)))
    crop = np.array(
        Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS)
    ).astype(np.float32)

    total = crop.sum()
    if total == 0:
        return None
    cy = (crop.sum(1) * np.arange(nh)).sum() / total
    cx = (crop.sum(0) * np.arange(nw)).sum() / total
    oy = int(round(14 - cy))
    ox = int(round(14 - cx))

    canvas = np.zeros((28, 28), dtype=np.float32)
    sy0, sx0 = max(0, oy), max(0, ox)
    sy1, sx1 = min(28, oy + nh), min(28, ox + nw)
    cy0, cx0 = sy0 - oy, sx0 - ox
    canvas[sy0:sy1, sx0:sx1] = crop[cy0:cy0 + (sy1-sy0), cx0:cx0 + (sx1-sx0)]
    return canvas / 255.0

def predict(img):
    x = img.reshape(1, 784)
    a1 = relu(x @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    a3 = softmax(a2 @ W3 + b3)
    return int(np.argmax(a3)), float(np.max(a3)) * 100

root = tk.Tk()
root.title("Draw a digit")
CW = CH = 280
canvas = tk.Canvas(root, width=CW, height=CH, bg='white')
canvas.pack()
image = Image.new("L", (CW, CH), 255)
draw = ImageDraw.Draw(image)
last = [None, None]

def paint(e):
    if last[0] is not None:
        canvas.create_line(last[0], last[1], e.x, e.y, width=15, fill='black', capstyle=tk.ROUND)
        draw.line([last[0], last[1], e.x, e.y], fill=0, width=15)
    last[0], last[1] = e.x, e.y

def reset(e): last[0], last[1] = None, None

def clear():
    global image, draw
    canvas.delete("all")
    image = Image.new("L", (CW, CH), 255)
    draw = ImageDraw.Draw(image)

def guess():
    img = preprocess(image)
    if img is None:
        messagebox.showinfo("Result", "Draw something first")
        return
    d, c = predict(img)
    messagebox.showinfo("Result", f"{d}   ({c:.1f}% confidence)")

canvas.bind("<B1-Motion>", paint)
canvas.bind("<ButtonRelease-1>", reset)
tk.Button(root, text="Guess", command=guess).pack()
tk.Button(root, text="Clear", command=clear).pack()
root.mainloop()