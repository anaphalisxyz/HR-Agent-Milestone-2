from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from ui_contract import API_PATHS, load_personas, select_persona

# The backend remains the authority for identity, leave validation and actions.
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_TIMEOUT = httpx.Timeout(120.0, connect=5.0)

st.set_page_config(
    page_title="Nusantara Digital | HR Assistant",
    page_icon="\U0001F4BC",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Only static, trusted HTML/CSS is rendered with unsafe_allow_html.
st.markdown(
    """
    <style>
.stApp {
    background: #0B1220;
    color: #E2E8F0;
}

[data-testid="stHeader"] {
    background: #0B1220;
}

[data-testid="stSidebar"] {
    background: #111C2E;
    border-right: 1px solid #263449;
}

.block-container {
    max-width: 1360px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hr-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    margin: 0.6rem 0 1.7rem;
}

.hr-logo {
    width: 42px;
    height: 42px;
    min-width: 42px;
    display: grid;
    place-items: center;
    background: #0F766E;
    color: white;
    border-radius: 12px;
    font-weight: 700;
}

.hr-brand-name {
    color: #F1F5F9;
    font-size: 1.03rem;
    font-weight: 750;
}

.hr-brand-sub, .hr-note {
    color: #94A3B8;
    font-size: .84rem;
}

.hr-hero {
    background: linear-gradient(
        112deg, #172B45, #134E4A, #115E59
    );
    border: 1px solid #206B65;
    border-radius: 20px;
    padding: 32px 34px;
    margin-bottom: 1.35rem;
}

.hr-hero h1 {
    color: #FFFFFF !important;
    font-size: 2.15rem;
    font-weight: 720;
    margin: 0 0 10px;
}

.hr-hero p {
    color: #CCFBF1 !important;
    margin: 0;
}

[data-testid="stMetric"],
[data-testid="stChatMessage"],
[data-testid="stForm"] {
    background: #142033;
    border: 1px solid #2B3B50;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    min-height: 42px;
}

.stTextArea textarea {
    background: #0F1A2B;
    color: #F1F5F9;
    border-radius: 10px;
}

h1, h2, h3 {
    color: #F1F5F9;
    letter-spacing: -.025em;
}

.hr-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 99px;
    font-weight: 650;
    font-size: .82rem;
    margin: 4px 0 9px;
}

.hr-green {
    color: #86EFAC;
    background: #14532D;
}

.hr-amber {
    color: #FDE68A;
    background: #78350F;
}

.hr-blue {
    color: #93C5FD;
    background: #1E3A8A;
}

.hr-muted {
    color: #CBD5E1;
    background: #334155;
}
</style>
    """,
    unsafe_allow_html=True,
)


def request(method: str, path: str, token: str, **kwargs: Any) -> Any | None:
    """Call the documented API. Never perform database operations from the UI."""
    try:
        response = httpx.request(
            method,
            f"{API_URL}{path}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=API_TIMEOUT,
            **kwargs,
        )
    except httpx.TimeoutException:
        st.error("Server belum merespons. Untuk konfirmasi, coba lagi dengan proposal yang sama.")
        return None
    except httpx.RequestError:
        st.error("API tidak dapat dihubungi. Periksa server FastAPI dan API_URL.")
        return None

    if response.is_error:
        safe_errors = {
            401: "Sesi atau kredensial demo tidak valid.",
            403: "Akses ini tidak diizinkan untuk persona tersebut.",
            404: "Data atau proposal tidak ditemukan untuk persona ini.",
            409: "Konfirmasi konflik atau proposal tidak berlaku. Periksa riwayat pengajuan.",
            422: "Permintaan tidak memenuhi format yang diperlukan.",
            429: "Layanan sedang sibuk. Coba lagi sebentar.",
            503: "Layanan HR sedang tidak tersedia.",
        }
        st.error(f"API {response.status_code}: {safe_errors.get(response.status_code, 'Permintaan gagal diproses.')}")
        return None

    try:
        return response.json()
    except ValueError:
        st.error("API mengembalikan respons yang tidak dapat dibaca.")
        return None


def seconds(value: Any) -> str:
    return f"{value / 1000:.2f} s" if isinstance(value, (int, float)) else "-"


def percentage(value: Any) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "-"


def hero(title: str, subtitle: str) -> None:
    # Called only with fixed text declared in this source file.
    st.markdown(
        f'<div class="hr-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def outcome_label(outcome: str) -> None:
    # Both the label and CSS classes come from a fixed allowlist.
    labels = {
        "answered": ("hr-green", "Terjawab"),
        "action_proposed": ("hr-blue", "Proposal siap dikonfirmasi"),
        "abstained": ("hr-amber", "Tidak dapat menjawab / memproses"),
        "escalated": ("hr-blue", "Eskalasi"),
    }
    color, text = labels.get(outcome, ("hr-muted", "Respons diterima"))
    st.markdown(f'<span class="hr-pill {color}">{text}</span>', unsafe_allow_html=True)


def set_draft(text: str) -> None:
    st.session_state["hr_draft"] = text


def parse_expiry(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def render_proposal(proposal: dict[str, Any], token: str) -> None:
    proposal_id = proposal.get("proposal_id")
    if not isinstance(proposal_id, str) or not proposal_id:
        st.error("Proposal tidak valid. Ajukan ulang dari asisten.")
        return

    with st.container(border=True):
        st.subheader("Detail proposal cuti")
        cols = st.columns(3)
        types = {"annual": "Tahunan", "sick": "Sakit", "parental": "Orang tua"}
        cols[0].metric("Jenis cuti", types.get(proposal.get("leave_type"), "-"))
        cols[1].metric("Mulai", str(proposal.get("start_date", "-")))
        cols[2].metric("Selesai", str(proposal.get("end_date", "-")))
        st.markdown(f"**Hari kerja:** {proposal.get('business_days', '-')}")
        st.caption(f"Proposal: {proposal_id}")

        expiry = parse_expiry(proposal.get("expires_at"))
        expired = expiry is None or datetime.now(timezone.utc) >= expiry
        if expiry is not None:
            st.caption(f"Berlaku hingga: {expiry.astimezone():%d %b %Y, %H:%M %Z}")

        validation = proposal.get("validation_summary", [])
        if validation:
            with st.expander("Hasil validasi", expanded=False):
                for item in validation:
                    st.write(item)

        confirmed = st.session_state.get("hr_confirmed", {}).get(proposal_id)
        if confirmed:
            st.success("Permintaan berhasil dibuat. Status: pending_manager_review.")
            st.caption(f"Request ID: {confirmed.get('request_id', '-')}")
            st.caption(f"Audit reference: {confirmed.get('audit_reference', '-')}")
            return

        if expired:
            st.warning("Proposal kedaluwarsa atau waktunya tidak valid. Siapkan proposal baru.")
            return

        if proposal.get("requires_confirmation") is not True:
            st.error("Proposal tidak memenuhi kontrak konfirmasi.")
            return

        st.warning("Belum diajukan. Konfirmasi hanya membuat permintaan pending, bukan persetujuan cuti.")
        acknowledgement = st.checkbox(
            "Saya telah memeriksa detail dan ingin mengajukan permintaan ini.",
            key=f"hr_ack_{proposal_id}",
        )
        key_name = f"idem_{proposal_id}"
        st.session_state.setdefault(key_name, str(uuid.uuid4()))

        if st.button(
            "Konfirmasi pengajuan",
            type="primary",
            disabled=not acknowledgement,
            key=f"hr_confirm_{proposal_id}",
            use_container_width=True,
        ):
            # Keep the same idempotency key even if a network failure occurs.
            with st.spinner("Mengonfirmasi proposal..."):
                result = request(
                    "POST",
                    API_PATHS["confirm"].format(proposal_id=proposal_id),
                    token,
                    json={"idempotency_key": st.session_state[key_name]},
                )
            if (
                isinstance(result, dict)
                and result.get("request_id")
                and result.get("status") == "pending_manager_review"
            ):
                st.session_state.setdefault("hr_confirmed", {})[proposal_id] = result
                st.session_state.pop("hr_requests", None)
                st.rerun()
            elif result is not None:
                st.error("Status konfirmasi tidak sesuai kontrak. Periksa riwayat sebelum mencoba lagi.")


def render_trace(result: dict[str, Any], token: str) -> None:
    trace_id = result.get("trace_id")
    with st.expander("Trace dan detail eksekusi", expanded=False):
        st.caption(f"Trace ID: {trace_id or '-'}")
        tools = result.get("tool_calls", [])
        if tools:
            st.dataframe(tools, hide_index=True, use_container_width=True)

        if not isinstance(trace_id, str) or not re.fullmatch(r"TR-[a-fA-F0-9]{32}", trace_id):
            return

        if st.button("Muat diagnostics", key=f"hr_trace_btn_{trace_id}", use_container_width=True):
            data = request("GET", f"/api/v1/traces/{trace_id}", token)
            if isinstance(data, dict):
                st.session_state["hr_trace"] = (trace_id, data)

        saved = st.session_state.get("hr_trace")
        if saved and saved[0] == trace_id:
            trace = saved[1]
            diagnostics = trace.get("diagnostics", {})
            if diagnostics:
                c1, c2 = st.columns(2)
                c1.metric("Model calls", diagnostics.get("model_calls", "-"))
                c2.metric("Verifikasi", diagnostics.get("verification_status") or "-")
                st.caption("Diagnostics yang disamarkan oleh backend")
                st.json(diagnostics, expanded=False)
            else:
                st.info("Trace ini tidak memiliki diagnostics tambahan.")
            if trace.get("error_code"):
                st.caption(f"Error code: {trace['error_code']}")


def assistant_page(token: str) -> None:
    hero("Asisten HR", "Tanyakan kebijakan perusahaan, saldo cuti, atau siapkan pengajuan cuti.")

    left, right = st.columns([2.15, 1], gap="large")
    with left:
        st.subheader("Percakapan")
        st.caption("Mulai dengan pertanyaan singkat. Setiap permintaan diproses secara independen.")
        quick = st.columns(3)
        prompts = (
            ("Jatah cuti", "Berapa jatah cuti tahunan pegawai tetap?"),
            ("Saldo saya", "Berapa saldo cuti saya saat ini?"),
            ("Aturan WFH", "Boleh WFH berapa hari per minggu?"),
        )
        for column, (label, prompt) in zip(quick, prompts):
            column.button(label, on_click=set_draft, args=(prompt,), use_container_width=True)

        with st.form("hr_ask_form", clear_on_submit=False):
            message = st.text_area(
                "Pertanyaan atau permintaan",
                key="hr_draft",
                height=112,
                placeholder="Contoh: Berapa jatah cuti tahunan pegawai tetap?",
                max_chars=4000,
            )
            submitted = st.form_submit_button("Kirim pertanyaan", type="primary", use_container_width=True)

        if submitted:
            if not message.strip():
                st.warning("Masukkan pertanyaan terlebih dahulu.")
            else:
                st.session_state.pop("last_chat", None)
                st.session_state.pop("hr_trace", None)
                with st.spinner("Asisten mencari informasi dan memeriksa jawaban..."):
                    result = request("POST", API_PATHS["chat"], token, json={"message": message.strip()})
                if isinstance(result, dict):
                    # Keep only the latest response in the current user's session.
                    st.session_state["last_chat"] = result

        result = st.session_state.get("last_chat")
        if isinstance(result, dict):
            with st.chat_message("assistant"):
                outcome_label(str(result.get("outcome", "")))
                st.write(result.get("answer", ""))
                st.caption(f"Trace: {result.get('trace_id', '-')}")
            proposal = result.get("action_proposal")
            if isinstance(proposal, dict):
                render_proposal(proposal, token)
            render_trace(result, token)

    with right:
        st.subheader("Bukti & informasi")
        result = st.session_state.get("last_chat")
        if not isinstance(result, dict):
            with st.container(border=True):
                st.markdown("**Sumber jawaban**")
                st.caption("Sitasi kebijakan, tool yang digunakan, dan waktu respons akan muncul setelah pertanyaan dikirim.")
            with st.container(border=True):
                st.markdown("**Pengajuan cuti**")
                st.write("Proposal dibuat terlebih dahulu. Pengajuan membutuhkan konfirmasi Anda dan tetap menunggu peninjauan manajer.")
        else:
            usage = result.get("usage", {}) or {}
            c1, c2 = st.columns(2)
            c1.metric("Waktu respons", seconds(usage.get("latency_ms")))
            c2.metric("Sitasi", len(result.get("citations", []) or []))
            citations = result.get("citations", []) or []
            if citations:
                for citation in citations:
                    with st.container(border=True):
                        st.markdown(f"**{citation.get('document_id', '-')}**")
                        st.write(citation.get("title", ""))
                        st.caption(citation.get("section", ""))
                        st.write(citation.get("excerpt", ""))
            else:
                with st.container(border=True):
                    st.caption("Tidak ada sitasi dokumen pada respons ini. Data saldo dan tindakan berasal dari tool backend.")
            with st.container(border=True):
                st.markdown("**Pemakaian model**")
                st.write(f"Input tokens: {usage.get('input_tokens', '-')}")
                st.write(f"Output tokens: {usage.get('output_tokens', '-')}")
                cost = usage.get("estimated_cost")
                st.caption("Estimasi biaya belum dikonfigurasi" if cost is None else f"Estimasi biaya: {cost:.6g}")


def requests_page(token: str) -> None:
    hero("Permintaan cuti", "Lihat riwayat pengajuan dan status peninjauan manajer.")
    if st.button("Muat ulang riwayat", type="primary"):
        with st.spinner("Mengambil riwayat dari sistem HR..."):
            data = request("GET", API_PATHS["my_requests"], token)
        if isinstance(data, list):
            st.session_state["hr_requests"] = data

    rows = st.session_state.get("hr_requests")
    if rows is None:
        st.info("Klik Muat ulang riwayat untuk mengambil data milik persona aktif.")
        return

    counts = st.columns(3)
    counts[0].metric("Total permintaan", len(rows))
    counts[1].metric("Menunggu review", sum(row.get("status") == "pending_manager_review" for row in rows))
    counts[2].metric("Disetujui", sum(row.get("status") == "approved" for row in rows))

    if not rows:
        st.info("Belum ada permintaan cuti.")
        return

    labels = {"pending_manager_review": "Menunggu review manajer", "approved": "Disetujui", "cancelled": "Dibatalkan", "rejected": "Ditolak"}
    types = {"annual": "Tahunan", "sick": "Sakit", "parental": "Orang tua"}
    table = [
        {
            "Request ID": row.get("request_id", ""),
            "Jenis": types.get(row.get("leave_type"), row.get("leave_type", "")),
            "Mulai": row.get("start_date", ""),
            "Selesai": row.get("end_date", ""),
            "Hari kerja": row.get("business_days"),
            "Status": labels.get(row.get("status"), row.get("status", "")),
        }
        for row in rows
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Status berasal langsung dari database melalui API. Approval tidak dilakukan oleh asisten.")


def monitoring_page(token: str, is_admin: bool) -> None:
    hero("Monitoring", "Metrik operasional, latency, dan alert agregat untuk monitoring admin.")
    if not is_admin:
        st.info("Pilih persona Monitoring Admin untuk membuka halaman ini. API tetap memvalidasi izin akses.")
        return

    if st.button("Muat ulang monitoring", type="primary"):
        with st.spinner("Mengambil metrik dan alert..."):
            summary = request("GET", API_PATHS["monitoring_summary"], token)
            alerts = request("GET", API_PATHS["monitoring_alerts"], token)
        if isinstance(summary, dict):
            st.session_state["hr_monitor_summary"] = summary
        if isinstance(alerts, dict):
            st.session_state["hr_monitor_alerts"] = alerts.get("alerts", [])

    summary = st.session_state.get("hr_monitor_summary")
    if not isinstance(summary, dict):
        st.info("Klik Muat ulang monitoring untuk membaca metrik terbaru.")
        return

    columns = st.columns(4)
    columns[0].metric("Total request", summary.get("total_requests", "-"))
    columns[1].metric("Error rate", percentage(summary.get("error_rate")))
    columns[2].metric("P95 latency", seconds(summary.get("p95_latency_ms")))
    columns[3].metric("Rata-rata latency", seconds(summary.get("average_latency_ms")))

    st.subheader("Latency historis")
    avg = summary.get("average_latency_ms")
    p95 = summary.get("p95_latency_ms")
    if isinstance(avg, (int, float)) and isinstance(p95, (int, float)):
        latency = pd.DataFrame({"Metrik": ["Rata-rata", "P95", "Ambang alert P95"], "Detik": [avg / 1000, p95 / 1000, 8.0]})
        st.bar_chart(latency, x="Metrik", y="Detik", color="#0f766e", use_container_width=True)
    else:
        st.caption("Belum ada sampel latency yang cukup.")

    st.subheader("Alert aktif")
    alerts = st.session_state.get("hr_monitor_alerts", summary.get("alerts", [])) or []
    if not alerts:
        st.success("Tidak ada alert aktif berdasarkan metrik yang tersedia.")
    for alert in alerts:
        with st.container(border=True):
            st.warning(str(alert.get("rule_id", "Alert")))
            st.write(f"Metrik: {alert.get('metric', '-')}")
            observed = alert.get("observed_value")
            threshold = alert.get("threshold")
            if isinstance(observed, (int, float)) and isinstance(threshold, (int, float)):
                if str(alert.get("metric", "")).endswith("_ms"):
                    st.write(f"Aktual: {observed/1000:.2f} s | Ambang: {threshold/1000:.2f} s")
                else:
                    st.write(f"Aktual: {observed:.4g} | Ambang: {threshold:.4g}")
            st.caption(f"Owner: {alert.get('owner', '-')} | Sampel: {alert.get('sample_count', '-')}")
            st.write(alert.get("response", ""))

    with st.expander("Data monitoring"):
        st.json(summary, expanded=False)


# Persona selection uses the supplied contract, including clearing last_chat and
# idempotency keys. All additional UI state is also isolated on identity change.
st.sidebar.markdown(
    '<div class="hr-brand"><div class="hr-logo">ND</div><div><div class="hr-brand-name">Nusantara Digital</div><div class="hr-brand-sub">HR Assistant</div></div></div>',
    unsafe_allow_html=True,
)
personas = load_personas(Path(__file__).with_name("demo_personas.json"))
previous_identity = st.session_state.get("active_employee_id")
persona = st.sidebar.selectbox("Persona demo", personas, format_func=lambda item: item["label"], key="persona_selector")
select_persona(st.session_state, persona)
if previous_identity != persona["employee_id"]:
    for key in (
        "hr_draft", "hr_confirmed", "hr_requests", "hr_monitor_summary",
        "hr_monitor_alerts", "hr_trace",
    ):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("hr_ack_"):
            st.session_state.pop(key, None)

st.sidebar.caption(persona["scenario"])
st.sidebar.divider()
page = st.sidebar.radio("Navigasi", ["Asisten HR", "Permintaan cuti", "Monitoring"], key="hr_page")
st.sidebar.divider()
st.sidebar.caption("Data dan token sepenuhnya sintetis untuk pembelajaran. Jangan memasukkan rahasia atau data pribadi nyata.")
with st.sidebar.expander("Koneksi backend"):
    st.text(API_URL)
    if st.button("Cek readiness", use_container_width=True):
        try:
            ready = httpx.get(f"{API_URL}/readyz", timeout=10.0)
            ready.raise_for_status()
            payload = ready.json()
            if payload.get("status") == "ready":
                st.success("Backend siap")
                if payload.get("cache_degraded"):
                    st.caption("Redis tidak tersedia; backend tetap berfungsi.")
            else:
                st.warning("Backend belum siap.")
        except (httpx.HTTPError, ValueError):
            st.error("Backend tidak siap atau tidak dapat dihubungi.")

token = persona["demo_token"]
if page == "Asisten HR":
    assistant_page(token)
elif page == "Permintaan cuti":
    requests_page(token)
else:
    # This UI hint is not authorization; the backend enforces admin access.
    monitoring_page(token, persona["employee_id"].upper().startswith("ADM-"))
