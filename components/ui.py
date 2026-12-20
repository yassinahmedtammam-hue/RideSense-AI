from base64 import b64encode
from html import escape
import streamlit as st
from config.settings import ASSETS

COLORS = ["#00E5B0", "#38BDF8", "#9486FF", "#F59E0B", "#F472B6", "#5EEAD4", "#A3E635", "#F43F5E"]
PATHS = [
    "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    "M12 3l2.3 6.7L21 12l-6.7 2.3L12 21l-2.3-6.7L3 12l6.7-2.3zM19 2v5M16.5 4.5h5",
    "M4 20V11M12 20V4M20 20V8",
    "M2 6l7-3 6 3 7-3v15l-7 3-6-3-7 3zM9 3v15M15 6v15",
    "M3 20V4M3 20h18M7 15l5-6 4 3 5-7",
    "M12 2l10 6-10 5L2 8zM2 12l10 5 10-5M2 16l10 6 10-6",
    "M9 18h6M10 22h4M9 15C9 13 5 13 5 8a7 7 0 0 1 14 0c0 5-4 5-4 7M12 14V9",
    "M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0M8 12l3 3 5-6",
    "M3 6a9 3 0 1 0 18 0 9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0",
    "M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M12 11v6M12 7v.5",
    "M1 16a4 4 0 1 0 8 0 4 4 0 1 0-8 0M15 16a4 4 0 1 0 8 0 4 4 0 1 0-8 0M5 16l5-8h6l-5 8H5M11 16 9 5H6M19 16 15 4h3",
    "M5 21v-2a6 5 0 0 1 12 0v2M7 7a4 4 0 1 0 8 0 4 4 0 1 0-8 0M17 11l2 2 4-5",
    "M5 21v-2a7 5 0 0 1 14 0v2M8 7a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
    "M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M12 6v6l4 2"
]


def icon(i):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{PATHS[i]}"/></svg>'


def uri(data):
    return "data:image/svg+xml;base64," + b64encode(data).decode()


def styles():
    css = (ASSETS / "styles.css").read_text(encoding="utf8")
    css += ":root{--art:url(" + uri((ASSETS/"hero.svg").read_bytes()) + ")}"
    for i in range(10):
        css += ".st-key-nav%d{--icon:url(%s)}" % (i, uri(icon(i).encode()))
    st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def title(name, subtitle):
    html(f'<h1>{escape(name)}</h1><div class="sub">{escape(subtitle)}</div>')


def stats(*items):
    blocks = ""
    for i, (label, value, note, symbol) in enumerate(items):
        blocks += f'<div class="stat" style="--tone:{COLORS[i]}"><div class="label"><i>{icon(symbol)}</i>{escape(label)}</div><b>{escape(str(value))}</b><small>{escape(note)}</small></div>'
    html(f'<div class="stats s{len(items)}" style="--n:{len(items)}">{blocks}</div>')


def panel(key):
    return st.container(key="panel" + key)


def insight(text):
    html('<div class="panel">' + text + '</div>')


def go(index):
    st.session_state.page = index
