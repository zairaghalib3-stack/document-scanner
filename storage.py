import time

import cv2
import streamlit as st

from auth import get_client

BUCKET = "scans"


def _png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def save_scan(name, mode, original, final):
    """original aur final OpenCV images hain (numpy arrays)."""
    sb = get_client()
    uid = st.session_state["user"].id
    stamp = int(time.time())
    p_orig = f"{uid}/{stamp}_original.png"
    p_final = f"{uid}/{stamp}_final.png"
    opts = {"content-type": "image/png"}
    sb.storage.from_(BUCKET).upload(p_orig, _png(original), opts)
    sb.storage.from_(BUCKET).upload(p_final, _png(final), opts)
    sb.table("scans").insert(
        {"name": name, "mode": mode, "original_path": p_orig, "final_path": p_final}
    ).execute()


def list_scans():
    sb = get_client()
    return sb.table("scans").select("*").order("created_at", desc=True).execute().data


def delete_scan(scan):
    sb = get_client()
    sb.storage.from_(BUCKET).remove([scan["original_path"], scan["final_path"]])
    sb.table("scans").delete().eq("id", scan["id"]).execute()


def my_documents_page():
    st.title("🗂️ My Documents")
    try:
        scans = list_scans()
    except Exception as e:
        st.error(f"Documents load nahi hue: {e}")
        return
    if not scans:
        st.info("Abhi koi saved scan nahi hai. Scanner se scan karke Save dabayein.")
        return
    sb = get_client()
    for s in scans:
        with st.container(border=True):
            c1, c2 = st.columns([1, 2])
            data = sb.storage.from_(BUCKET).download(s["final_path"])
            with c1:
                st.image(data)
            with c2:
                st.subheader(s["name"])
                st.caption(f"Mode: {s['mode']} | {s['created_at'][:16].replace('T', ' ')}")
                st.download_button(
                    "⬇️ Download PNG", data, file_name=f"{s['name']}.png",
                    mime="image/png", key=f"dl_{s['id']}",
                )
                if st.button("🗑️ Delete", key=f"del_{s['id']}"):
                    delete_scan(s)
                    st.rerun()