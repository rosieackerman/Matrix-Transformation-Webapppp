import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(page_title="Matrix Transform App", layout="centered")
st.title("Matrix Transformation Webapp")
st.write("""
This app demonstrates matrix-based geometric transformations:
- Translation  
- Scaling  
- Rotation  
- Shearing  
- Reflection  
""")

# -----------------------------
# MATRIX DEFINITIONS
# -----------------------------
def translation_matrix(tx, ty):
    return np.array([[1, 0, tx],
                     [0, 1, ty],
                     [0, 0, 1]], float)

def scaling_matrix(sx, sy, center=None):
    if center is None:
        cx, cy = 0, 0
    else:
        cx, cy = center
    T1 = translation_matrix(-cx, -cy)
    S = np.array([[sx, 0, 0],
                  [0, sy, 0],
                  [0, 0, 1]], float)
    T2 = translation_matrix(cx, cy)
    return T2 @ S @ T1

def rotation_matrix(angle_deg, center=None):
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, -s, 0],
                  [s,  c, 0],
                  [0,  0, 1]], float)
    if center is None:
        return R
    cx, cy = center
    return translation_matrix(cx, cy) @ R @ translation_matrix(-cx, -cy)

def shearing_matrix(shx, shy):
    return np.array([[1, shx, 0],
                     [shy, 1, 0],
                     [0, 0, 1]], float)

def reflection_matrix(axis, center=None):
    if axis == "x":
        M = np.array([[1, 0, 0],
                      [0,-1, 0],
                      [0, 0, 1]], float)
    elif axis == "y":
        M = np.array([[-1, 0, 0],
                      [ 0, 1, 0],
                      [ 0, 0, 1]], float)
    elif axis == "y=x":
        M = np.array([[0, 1, 0],
                      [1, 0, 0],
                      [0, 0, 1]], float)
    if center is None:
        return M
    cx, cy = center
    return translation_matrix(cx, cy) @ M @ translation_matrix(-cx, -cy)

# -----------------------------
# APPLY TRANSFORMATION
# -----------------------------
def apply_transform(img_arr, M):
    h, w = img_arr.shape[:2]
    inv = np.linalg.inv(M)

    # grid output
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    coords = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])

    src = inv @ coords
    x_src = src[0] / src[2]
    y_src = src[1] / src[2]

    out = np.zeros_like(img_arr)

    # bilinear interpolation per channel
    for ch in range(img_arr.shape[2]):
        channel = img_arr[:, :, ch]

        x0 = np.floor(x_src).astype(int)
        y0 = np.floor(y_src).astype(int)
        x1 = x0 + 1
        y1 = y0 + 1

        x0 = np.clip(x0, 0, w-1)
        x1 = np.clip(x1, 0, w-1)
        y0 = np.clip(y0, 0, h-1)
        y1 = np.clip(y1, 0, h-1)

        Ia = channel[y0, x0]
        Ib = channel[y0, x1]
        Ic = channel[y1, x0]
        Id = channel[y1, x1]

        wa = (x1 - x_src) * (y1 - y_src)
        wb = (x_src - x0) * (y1 - y_src)
        wc = (x1 - x_src) * (y_src - y0)
        wd = (x_src - x0) * (y_src - y0)

        out[:, :, ch] = (Ia*wa + Ib*wb + Ic*wc + Id*wd).reshape(h, w)

    return out.astype(np.uint8)

# -----------------------------
# STREAMLIT UI
# -----------------------------
uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])

tool = st.sidebar.selectbox("Choose transformation", 
    ["Translation","Scaling","Rotation","Shearing","Reflection"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
    center = (w/2, h/2)

    st.image(arr, caption="Original Image", use_column_width=True)

    if tool == "Translation":
        tx = st.sidebar.slider("Translate X", -200, 200, 0)
        ty = st.sidebar.slider("Translate Y", -200, 200, 0)
        M = translation_matrix(tx, ty)

    elif tool == "Scaling":
        sx = st.sidebar.slider("Scale X", 0.1, 3.0, 1.0)
        sy = st.sidebar.slider("Scale Y", 0.1, 3.0, 1.0)
        M = scaling_matrix(sx, sy, center=center)

    elif tool == "Rotation":
        angle = st.sidebar.slider("Angle", -180, 180, 0)
        M = rotation_matrix(angle, center=center)

    elif tool == "Shearing":
        shx = st.sidebar.slider("Shear X", -1.0, 1.0, 0.0)
        shy = st.sidebar.slider("Shear Y", -1.0, 1.0, 0.0)
        M = shearing_matrix(shx, shy)

    elif tool == "Reflection":
        axis = st.sidebar.selectbox("Axis", ["x", "y", "y=x"])
        M = reflection_matrix(axis, center=center)

    transformed = apply_transform(arr, M)
    st.image(transformed, caption="Transformed Image", use_column_width=True)

    st.subheader("Matrix Used")
    st.code(M)

else:
    st.info("Upload an image to start.")
