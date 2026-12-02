"""SignBridge AI — Recognition History Workspace View.

Midnight Signal Official Implementation for Session Gesture Auditing.
Aggregates live webcam and video upload recognition events, supports
real-time filtering, tabular sorting, CSV export, and safe history purge.

Strictly 100% ISL human communication focus.
"""

import html
import io
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
from SignBridgeAI.app.components.tokens import (
    BORDER,
    PRIMARY_CYAN,
    STATUS_SUCCESS,
    STATUS_WARNING,
    STATUS_ERROR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from SignBridgeAI.app.components.icons import get_lucide_svg
from SignBridgeAI.app.components.cards import render_metric_card
from SignBridgeAI.app.components.feedback import render_alert, render_empty_state, render_status_badge
from SignBridgeAI.app.components.inputs import render_search_input


def get_aggregated_history(
    webrtc_state: Any,
    uploaded_history: List[Dict[str, Any]],
    translator: Optional[GlossToEnglishTranslator],
    alphabet_state: Any = None,
) -> List[Dict[str, Any]]:
    """Aggregate records across Phase 1 live stream, Phase 2 fingerspelling, and uploads."""
    records: List[Dict[str, Any]] = []

    # 1. Phase 1 live stream snapshot history
    if webrtc_state is not None:
        try:
            _, webrtc_hist = webrtc_state.get_snapshot()
            for ts, s_lbl, conf in webrtc_hist:
                trans = translator.translate([s_lbl]) if translator else s_lbl
                records.append({
                    "Time": ts,
                    "Source": "Live Webcam (Phase 1)",
                    "Sign": s_lbl,
                    "Confidence": f"{conf * 100:.1f}%",
                    "RawScore": conf,
                    "Status": "Confirmed" if conf >= 0.65 else "Uncertain",
                    "Translation": trans,
                })
        except Exception:
            pass

    # 2. Phase 2 fingerspelling completed words & active buffer / session events
    if alphabet_state is not None:
        try:
            a_snap = alphabet_state.get_snapshot()
            for w_rec in a_snap.get("completed_word_records", []):
                raw_word = w_rec.get("raw_word", "")
                corr_word = w_rec.get("confirmed_correction")
                avg_c = float(w_rec.get("avg_confidence", 0.0))
                w_ts = w_rec.get("timestamp")
                ts_str = time.strftime("%H:%M:%S", time.localtime(w_ts)) if w_ts else time.strftime("%H:%M:%S")
                trans_val = corr_word if corr_word else raw_word
                records.append({
                    "Time": ts_str,
                    "Source": "Live Fingerspelling (Phase 2)",
                    "Sign": raw_word,
                    "Confidence": f"{avg_c * 100:.1f}%" if avg_c > 0 else "Manual",
                    "RawScore": avg_c if avg_c > 0 else None,
                    "Status": "Completed Word",
                    "Translation": f"Word '{trans_val}'" + (f" (Raw: {raw_word})" if corr_word and corr_word != raw_word else ""),
                })
            # If user has active uncommitted characters in buffer, reflect them as active buffer entry
            buf_text = a_snap.get("buffer_text", "")
            if buf_text:
                records.append({
                    "Time": time.strftime("%H:%M:%S"),
                    "Source": "Live Fingerspelling (Phase 2)",
                    "Sign": buf_text,
                    "Confidence": "In Progress",
                    "RawScore": None,
                    "Status": "Active Buffer",
                    "Translation": f"Forming '{buf_text}'",
                })
        except Exception:
            pass

    # 3. Uploaded video / image history
    for item in uploaded_history:
        s_lbl = item.get("Sign")
        if not s_lbl or str(s_lbl).strip().lower() == "none":
            continue
        conf_str = str(item.get("Confidence", "N/A"))
        raw_c: Optional[float] = None
        if conf_str.endswith("%"):
            try:
                raw_c = float(conf_str.replace("%", "").strip()) / 100.0
            except ValueError:
                raw_c = None

        status_str = "Confirmed" if (raw_c is not None and raw_c >= 0.65) else ("Manual / Experimental" if raw_c is None else "Low Confidence")
        records.append({
            "Time": item.get("Time", time.strftime("%H:%M:%S")),
            "Source": item.get("Source", "Video Upload"),
            "Sign": str(s_lbl),
            "Confidence": conf_str,
            "RawScore": raw_c,
            "Status": status_str,
            "Translation": item.get("Translation", str(s_lbl)),
        })

    return records


def render_history_page(
    webrtc_state: Any,
    translator: Optional[GlossToEnglishTranslator],
    alphabet_state: Any = None,
) -> None:
    """Render the official Midnight Signal Recognition History Workspace."""
    if "uploaded_history" not in st.session_state:
        st.session_state.uploaded_history = []
    if "confirm_clear_history" not in st.session_state:
        st.session_state.confirm_clear_history = False
    if alphabet_state is None:
        alphabet_state = st.session_state.get("alphabet_shared_state")

    # Header
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
            <div>
                <div style="font-size: 12px; font-weight: 700; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px;">
                    SIGNBRIDGE AI / RECOGNITION HISTORY
                </div>
                <h1 style="font-size: 26px; font-weight: 700; color: #F5F7FC; margin: 0; padding: 0;">
                    Recognition History
                </h1>
                <p style="font-size: 13px; color: #9BAAC2; margin: 4px 0 0 0;">
                    Review, search and manage ISL recognition events across Phase 1 signs, Phase 2 fingerspelling, and uploads.
                </p>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span class="sb-badge sb-badge-cyan">
                    <span class="sb-badge-dot"></span>
                    In-Memory Session Log
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_alert(
        "Session History is stored in volatile browser session memory only and clears when you refresh or close the app. "
        "Use Export Session History (CSV) below to save records locally.",
        level="info",
        title="Ephemeral Session Persistence Notice",
    )

    # Aggregate records
    records = get_aggregated_history(
        webrtc_state,
        st.session_state.uploaded_history,
        translator,
        alphabet_state=alphabet_state,
    )

    # Empty State Check
    if not records:
        st.write("")
        render_empty_state(
            title="No Recognition History Recorded",
            description="No recognition events have occurred in this session yet. Launch Live Translate or upload an ISL clip to record gestures or fingerspelled words.",
            icon_name="history",
        )
        return

    # Summary Metrics Row
    total_events = len(records)
    confirmed_events = sum(1 for r in records if r.get("Status") in ("Confirmed", "Completed Word"))
    unique_signs = len(set(r["Sign"] for r in records))
    latest_entry = records[-1]["Translation"] or records[-1]["Sign"]

    col1, col2, col3, col4 = st.columns(4, gap="small")
    with col1:
        render_metric_card("Total Gestures", str(total_events), "Logged Events", icon="activity")
    with col2:
        render_metric_card("Confirmed Results", str(confirmed_events), f"{confirmed_events/total_events*100:.0f}% Verified", icon="check", status_color=STATUS_SUCCESS)
    with col3:
        render_metric_card("Unique Entries", str(unique_signs), "Signs & Words", icon="layers")
    with col4:
        display_sent = latest_entry[:22] + "..." if len(latest_entry) > 22 else latest_entry
        render_metric_card("Latest Activity", f'"{display_sent}"', records[-1]["Source"], icon="sparkles", status_color=PRIMARY_CYAN)

    st.write("")

    # Filter Toolbar
    source_options = ["All Sources"] + sorted({r["Source"] for r in records})
    f_col1, f_col2, f_col3 = st.columns([2.0, 1.2, 1.0], gap="medium")
    with f_col1:
        search_query = st.text_input(
            "Search Recognition History",
            placeholder="Search by sign, word, translation, or source...",
            label_visibility="collapsed",
            key="history_search_box",
        )
    with f_col2:
        source_filter = st.selectbox(
            "Filter by Source",
            source_options,
            label_visibility="collapsed",
            key="history_source_filter",
        )
    with f_col3:
        sort_order = st.selectbox(
            "Sort Order",
            ["Newest First", "Oldest First"],
            label_visibility="collapsed",
            key="history_sort_order",
        )

    # Apply Filters
    filtered = records
    if search_query:
        q = search_query.strip().lower()
        filtered = [
            r for r in filtered
            if q in r["Sign"].lower()
            or q in r["Translation"].lower()
            or q in r["Source"].lower()
            or q in r["Time"].lower()
        ]

    if source_filter != "All Sources":
        filtered = [r for r in filtered if r["Source"] == source_filter]

    if sort_order == "Newest First":
        filtered = list(reversed(filtered))

    # Display Table
    st.write("")
    if not filtered:
        st.info("No recognition records match your filter criteria.")
    else:
        df = pd.DataFrame(filtered)
        display_df = df[["Time", "Source", "Sign", "Confidence", "Status", "Translation"]]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # History Actions (CSV Export + Destructive Clear)
    st.write("")
    act_col1, act_col2 = st.columns([1, 1], gap="medium")

    with act_col1:
        csv_buffer = io.StringIO()
        export_cols = ["Time", "Source", "Sign", "Confidence", "Status", "Translation"]
        pd.DataFrame(records)[export_cols].to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Export Session History (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"signbridge_history_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with act_col2:
        if not st.session_state.confirm_clear_history:
            if st.button("🗑️ Clear Session History", type="secondary", use_container_width=True):
                st.session_state.confirm_clear_history = True
                st.rerun()
        else:
            st.markdown(
                """
                <div class="sb-modal-box" role="alertdialog" aria-label="Confirm History Deletion">
                    <div style="font-weight: 700; color: #FF647C; font-size: 14px; margin-bottom: 6px;">
                        ⚠️ Confirm History Deletion
                    </div>
                    <div style="font-size: 12px; color: #9BAAC2; margin-bottom: 12px;">
                        Are you sure you want to purge all Phase 1, Phase 2 fingerspelling, and upload records from this session?
                        Saved files, datasets, and checkpoints remain untouched.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_yes, c_no = st.columns(2)
            with c_yes:
                if st.button("Yes, Clear All Records", type="primary", use_container_width=True):
                    if webrtc_state is not None:
                        try:
                            webrtc_state.clear_history()
                        except Exception:
                            pass
                    if alphabet_state is not None:
                        try:
                            alphabet_state.clear_tokens()
                        except Exception:
                            pass
                    if "uploaded_history" in st.session_state:
                        st.session_state.uploaded_history.clear()
                    st.session_state.alphabet_constructed_text = ""
                    st.session_state.alphabet_history = []
                    st.session_state.latest_confirmed_sign = None
                    st.session_state.confirm_clear_history = False
                    st.rerun()
            with c_no:
                if st.button("Cancel", type="secondary", use_container_width=True):
                    st.session_state.confirm_clear_history = False
                    st.rerun()
