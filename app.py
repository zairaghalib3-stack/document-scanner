import streamlit as st
import cv2
import numpy as np

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Professional Document Scanner",
    page_icon="📄",
    layout="wide"
)
from auth import require_login, logout_button

require_login()
logout_button()

from storage import save_scan, my_documents_page

page = st.sidebar.radio("📂 Menu", ["Scanner", "My Documents"])
if page == "My Documents":
    my_documents_page()
    st.stop()

mode = st.sidebar.radio(
    "🎨 Scan mode",
    ["Original", "Grayscale", "Black & White", "Magic Color"],
    index=2,
)

st.title("📄 Digital Image Processing - Document Scanner")

st.markdown("""
Upload your document image and convert it into a
clean, black-and-white scanned document.
""")

st.divider()


# ---------------- ORDER POINTS ----------------

def order_points(pts):
    pts = pts.reshape(4, 2)

    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[1] = pts[np.argmin(d)]  # Top-right
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    rect[3] = pts[np.argmax(d)]  # Bottom-left

    return rect


# ---------------- DOCUMENT PROCESSING ----------------

def process_document(img):
    if img is None or img.size == 0:
        return None

    orig = img.copy()

    height, width = img.shape[:2]

    if height < 50 or width < 50:
        return None

    # Resize without unnecessary enlargement
    scale = min(1.0, 1200 / max(height, width))

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    img_resized = cv2.resize(
        img,
        (new_width, new_height)
    )

    # Step 1: Grayscale
    gray = cv2.cvtColor(
        img_resized,
        cv2.COLOR_BGR2GRAY
    )

    # Blur
    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Step 2: Edge Detection
    edges = cv2.Canny(
        blur,
        75,
        200
    )

    # Step 3: Contour Detection
    contours_result = cv2.findContours(
        edges.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cnts = contours_result[-2]

    cnts = sorted(
        cnts,
        key=cv2.contourArea,
        reverse=True
    )[:10]

    doc = None

    for c in cnts:

        perimeter = cv2.arcLength(c, True)

        approx = cv2.approxPolyDP(
            c,
            0.02 * perimeter,
            True
        )

        if (
                len(approx) == 4
                and cv2.contourArea(approx) >
                0.10 * new_width * new_height
        ):
            doc = approx
            break

    if doc is None:
        return None

    # Draw detected document outline
    outline = img_resized.copy()

    cv2.drawContours(
        outline,
        [doc],
        -1,
        (0, 255, 0),
        3
    )

    # Convert resized coordinates to original coordinates
    scale_x = width / new_width
    scale_y = height / new_height

    original_points = doc.astype("float32")

    original_points[:, 0, 0] *= scale_x
    original_points[:, 0, 1] *= scale_y

    # Arrange four corners
    rect = order_points(original_points)

    # Step 4: Perspective Transformation
    output_width = 800
    output_height = 1100

    dst = np.array([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(
        rect,
        dst
    )

    warp = cv2.warpPerspective(
        orig,
        M,
        (output_width, output_height)
    )

    # Step 5: Adaptive Thresholding
    warp_gray = cv2.cvtColor(
        warp,
        cv2.COLOR_BGR2GRAY
    )

    warp_gray = cv2.medianBlur(
        warp_gray,
        3
    )

    scan = cv2.adaptiveThreshold(
        warp_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    return gray, edges, outline, warp, scan


def apply_mode(warp, mode):
    if mode == "Original":
        return warp
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    if mode == "Grayscale":
        return gray
    if mode == "Black & White":
        gray = cv2.medianBlur(gray, 3)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
    # Magic Color
    lab = cv2.cvtColor(warp, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def render_result(file, img, results, mode):
    gray, edges, outline, warp, _ = results
    scan = apply_mode(warp, mode)

    tab_final, tab_compare, tab_steps = st.tabs(
        ["✅ Final scan", "🔍 Before / After", "🛠️ Processing steps"]
    )

    with tab_final:
        show(scan, f"Final scan ({mode})")
        name = st.text_input(
            "Document ka naam",
            value=file.name.rsplit(".", 1)[0],
            key=f"name_{file.name}",
        )
        ok, buf = cv2.imencode(".png", scan)
        c1, c2 = st.columns(2)
        with c1:
            if ok:
                st.download_button(
                    "⬇️ Download PNG", buf.tobytes(),
                    file_name=f"{name}.png", mime="image/png",
                    key=f"dl_{file.name}",
                )
        with c2:
            if st.button("💾 Save scan", key=f"save_{file.name}", type="primary"):
                with st.spinner("Save ho raha hai..."):
                    try:
                        save_scan(name, mode, img, scan)
                        st.toast("Scan save ho gaya! ✅")
                    except Exception as e:
                        st.error(f"Save nahi hua: {e}")

    with tab_compare:
        c1, c2 = st.columns(2)
        with c1:
            show(img, "Before")
        with c2:
            show(scan, "After")

    with tab_steps:
        steps = [
            (gray, "1. Grayscale"), (edges, "2. Edge Detection"),
            (outline, "3. Contour"), (warp, "4. Perspective"), (scan, "5. Final"),
        ]
        for col, (im, cap) in zip(st.columns(5), steps):
            with col:
                show(im, cap)


def show(im, caption=""):
    if im.ndim == 3:
        st.image(im, channels="BGR", caption=caption, use_container_width=True)
    else:
        st.image(im, caption=caption, use_container_width=True)



# ---------------- IMAGE UPLOAD ----------------

tab_upload, tab_camera = st.tabs(["📁 Upload images", "📷 Use camera"])

with tab_upload:
    uploaded = st.file_uploader(
        "📤 Upload Document Images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

with tab_camera:
    camera = st.camera_input("Document ki photo lein")

uploaded_files = list(uploaded) if uploaded else []
if camera:
    uploaded_files.append(camera)

# ---------------- DISPLAY RESULTS ----------------

if uploaded_files:

    for file in uploaded_files:

        st.divider()
        st.subheader(f"📄 Result: {file.name}")

        try:
            file_bytes = np.asarray(
                bytearray(file.getvalue()),
                dtype=np.uint8
            )

            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img is None:
                st.error(f"Cannot read image: {file.name}")
                continue

            results = process_document(img)

            if results is None:
                st.error(
                    "Document ke 4 corners detect nahi hue. "
                    "Clear image aur proper background try karein."
                )
                st.image(
                    img,
                    channels="BGR",
                    caption="Original Image",
                    width=400
                )
                continue

            render_result(file, img, results, mode)

        except Exception as e:
            st.error(f"Error processing {file.name}: {str(e)}")

else:
    st.info("Please upload one or more document images to start scanning.")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Digital Image Processing Project | "
    "Developed by Zaira, Hira and Misbah"
)