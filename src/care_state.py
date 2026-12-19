"""Keep diaries, questionnaire answers and follow-up drafts scoped to one session."""

import streamlit as st

from .clinical_screening import UNREVIEWED, Screen, safety, safety_text


def register(record):
    state = st.session_state
    state.setdefault("diaries", {})[record.key] = record
    if record.profile:
        state.setdefault("personal_profiles", {})[record.key] = record.profile
    state["active_profile"] = record.key


def clear():
    state = st.session_state
    generation = state.get("upload_generation", 0) + 1
    # Include widget selections, mappings, prediction controls and follow-up drafts.
    state.clear()
    state["upload_generation"] = generation


def responses(key):
    return st.session_state.setdefault("questionnaires", {}).setdefault(key, {})


def screen_for(key):
    return responses(key).get("screen", Screen())


def show_alert(key):
    screen = screen_for(key)
    if safety(screen) != UNREVIEWED and safety_text(screen):
        st.error(safety_text(screen))
