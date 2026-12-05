import streamlit as st
from supabase import create_client


def get_client():
    # Har user ka apna client (session mix na ho)
    if "sb" not in st.session_state:
        st.session_state["sb"] = create_client(
            st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"]
        )
    return st.session_state["sb"]


def login_page():
    st.title("📄 Document Scanner")
    st.caption("Pehle login karein ya naya account banayein.")
    sb = get_client()
    tab_login, tab_signup = st.tabs(["🔑 Login", "📝 Sign up"])

    with tab_login:
        email = st.text_input("Email", key="login_email")
        pw = st.text_input("Password", type="password", key="login_pw")
        if st.button("Login"):
            try:
                res = sb.auth.sign_in_with_password({"email": email, "password": pw})
                st.session_state["user"] = res.user
                st.rerun()
            except Exception as e:
                st.error(f"Login nahi hua: {e}")

    with tab_signup:
        email2 = st.text_input("Email", key="signup_email")
        pw2 = st.text_input("Password (kam az kam 6 characters)", type="password", key="signup_pw")
        if st.button("Create account"):
            try:
                res = sb.auth.sign_up({"email": email2, "password": pw2})
                if res.session:
                    st.session_state["user"] = res.user
                    st.rerun()
                else:
                    st.info("Account ban gaya. Ab Login tab se login karein.")
            except Exception as e:
                st.error(f"Signup nahi hua: {e}")


def require_login():
    if "user" not in st.session_state:
        login_page()
        st.stop()


def logout_button():
    st.sidebar.caption(f"👤 {st.session_state['user'].email}")
    if st.sidebar.button("Logout",key="logout_btn"):
        get_client().auth.sign_out()
        st.session_state.clear()
        st.rerun()