import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import risk_engine

TEAL = "#0F766E"
CYAN = "#06B6D4"
LCYAN = "#22D3EE"
CORAL = "#DC2626"
AMBER = "#F59E0B"
GRADES = ["A", "B", "C", "D", "E", "F", "G"]
HOMES = ["Rent", "Mortgage", "Own", "Other"]
INTENTS = [
    "Education",
    "Medical",
    "Venture",
    "Debt Consolidation",
    "Personal",
    "Home Improvement",
]
PURPOSE_COLORS = {
    "Education": TEAL,
    "Medical": CYAN,
    "Venture": "#10B981",
    "Debt Consolidation": "#FB7185",
    "Personal": "#6366F1",
    "Home Improvement": AMBER,
}

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_model_bundle() -> dict:
    """Load and cache the CatBoost model bundle across reruns."""
    return risk_engine.load_model_bundle()


def inject_styles() -> None:
    """Apply subtle custom styling matching the dashboard design."""
    st.markdown(
        """
        <style>
          .block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1400px; }
          .cr-pill { display:inline-flex; align-items:center; gap:6px; border-radius:999px;
                     padding:4px 12px; font-size:13px; font-weight:600; }
          .cr-ok { background:#ECFDF5; color:#15803D; }
          .cr-bad { background:#FEF2F2; color:#B91C1C; }
          .cr-grade { border:1px solid #99F6E4; background:#F0FDFA; color:#0F766E;
                      border-radius:6px; padding:2px 10px; font-size:13px; font-family:monospace; }
          .cr-stat { background:#F8FAFC; border:1px solid #E5E7EB; border-radius:10px; padding:10px 14px; }
          .cr-stat small { display:block; font-size:12px; color:#64748B; margin-bottom:2px; }
          .cr-stat b { font-size:20px; font-weight:600; color:#0F172A; }
          .cr-shap { display:inline-block; border-radius:999px; padding:2px 10px; font-size:12px;
                     font-weight:500; margin:2px 4px 2px 0; border:1px solid; }
          .cr-shap-up { background:#FEF2F2; color:#B91C1C; border-color:#FECACA; }
          .cr-shap-down { background:#ECFDF5; color:#047857; border-color:#A7F3D0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_grade_chart(history: list[dict]) -> go.Figure:
    """Build bar chart of average default probability per loan grade."""
    by_grade = {g: [] for g in GRADES}
    for h in history:
        if h["grade"] in by_grade:
            by_grade[h["grade"]].append(float(h["prob"]))

    avgs = [round(sum(by_grade[g]) / len(by_grade[g]), 1) if by_grade[g] else 0.0 for g in GRADES]
    texts = [f"{v:.1f}%" if by_grade[g] else "–" for g, v in zip(GRADES, avgs)]
    colors = ["#99F6E4", "#5EEAD4", LCYAN, CYAN, "#14B8A6", "#0D9488", TEAL]

    fig = go.Figure(
        go.Bar(
            x=GRADES,
            y=avgs,
            text=texts,
            textposition="outside",
            marker_color=colors,
            hovertemplate="Grade %{x}: %{y:.1f}% avg<extra></extra>",
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(visible=False, range=[0, 112]),
        xaxis=dict(showgrid=False, tickfont=dict(size=13, color="#0F172A")),
    )
    return fig


def build_risk_chart(global_factors: list[dict], active_item: dict | None, mode: str) -> go.Figure:
    """Build horizontal bar chart for global model importances or applicant SHAP."""
    if mode == "Applicant SHAP" and active_item and active_item.get("shap"):
        rows = active_item["shap"][:4]
        labels = [r["feature"] for r in rows][::-1]
        vals = [min(100.0, abs(float(r["impact_pct"]))) for r in rows][::-1]
        colors = [CORAL if r["direction"] == "increases_risk" else TEAL for r in rows][::-1]
        texts = [f"{'+' if r['impact_pct'] > 0 else ''}{r['impact_pct']:.1f}%" for r in rows][::-1]
    else:
        rows = global_factors[:4]
        palette = [TEAL, "#14B8A6", CYAN, LCYAN]
        labels = [r["feature"] for r in rows][::-1]
        vals = [float(r["importance"]) for r in rows][::-1]
        colors = [palette[i % len(palette)] for i in range(len(rows))][::-1]
        texts = [f"{r['importance']:.1f}%" for r in rows][::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=[100] * len(labels),
            orientation="h",
            marker_color="#F1F5F9",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=vals,
            text=texts,
            textposition="outside",
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{text}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        barmode="overlay",
        height=245,
        margin=dict(l=8, r=48, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[0, 118]),
        yaxis=dict(tickfont=dict(size=13, color="#0F172A")),
    )
    return fig


def build_purpose_mix_chart(history: list[dict]) -> go.Figure:
    """Build donut chart summarizing evaluated loan purposes."""
    total = len(history)
    if total == 0:
        fig = go.Figure(
            go.Pie(
                labels=["Empty"],
                values=[1],
                hole=0.68,
                marker=dict(colors=["#F1F5F9"]),
                textinfo="none",
                hoverinfo="skip",
            )
        )
    else:
        counts: dict[str, int] = {}
        for h in history:
            counts[h["purpose"]] = counts.get(h["purpose"], 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        labels = [k for k, _ in ordered]
        values = [v for _, v in ordered]
        colors = [PURPOSE_COLORS.get(k, "#64748B") for k in labels]
        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.68,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hovertemplate="%{label}: %{value} apps (%{percent})<extra></extra>",
            )
        )

    center_label = f"{total} App" if total == 1 else f"{total} Apps"
    fig.update_layout(
        height=245,
        margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="v", yanchor="middle", y=0.5, font=dict(size=12)),
        annotations=[dict(text=f"<b>{center_label}</b>", x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#0F172A"))],
    )
    return fig


def build_home_ownership_chart(history: list[dict]) -> go.Figure:
    """Build grouped bar chart for share and average default rate by home ownership."""
    total = len(history)
    by_home = {k: [] for k in HOMES}
    for h in history:
        if h["home"] in by_home:
            by_home[h["home"]].append(float(h["prob"]))

    shares = [round((len(by_home[k]) / total) * 100, 1) if total else 0.0 for k in HOMES]
    defaults = [round(sum(by_home[k]) / len(by_home[k]), 1) if by_home[k] else 0.0 for k in HOMES]

    fig = go.Figure(
        [
            go.Bar(name="Share (%)", x=HOMES, y=shares, marker_color=CYAN),
            go.Bar(name="Default (%)", x=HOMES, y=defaults, marker_color=TEAL),
        ]
    )
    fig.update_layout(
        barmode="group",
        height=245,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(visible=False, range=[0, 105]),
        xaxis=dict(showgrid=False, tickfont=dict(size=13, color="#0F172A")),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return fig


def render_result_banner(item: dict | None) -> None:
    """Render the Latest Evaluation Result card."""
    with st.container(border=True):
        if not item:
            st.subheader("Latest Evaluation Result")
            st.info("Belum ada evaluasi. Isi form di sebelah kiri lalu klik **Evaluate & Add to List**.")
            return

        safe_name = html.escape(str(item["name"]))
        safe_grade = html.escape(str(item["grade"]))
        pill_cls = "cr-ok" if item["ok"] else "cr-bad"
        pill_text = "Approved — Low Risk" if item["ok"] else "High Risk — Declined"
        bar_grad = "linear-gradient(90deg,#0F766E,#06B6D4)" if item["ok"] else "linear-gradient(90deg,#F59E0B,#DC2626)"
        bar_width = min(max(float(item["prob"]), 0.0), 100.0)

        left_col, right_col = st.columns([1.8, 1.1], gap="medium")
        with left_col:
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span style="font-size:14px;color:#64748B;">Latest Evaluation Result</span>
                  <span class="cr-grade">Grade {safe_grade}</span>
                </div>
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-top:10px;">
                  <span style="font-size:28px;font-weight:600;color:#0F172A;">{safe_name}</span>
                  <span class="cr-pill {pill_cls}">● {pill_text}</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:14px;color:#64748B;margin-top:12px;">
                  <span>Default Probability: <b style="color:#0F172A;">{item['prob']:.1f}%</b></span>
                  <span>Max {risk_engine.APPROVAL_THRESHOLD_PCT:.1f}%</span>
                </div>
                <div style="height:10px;border-radius:999px;background:#F1F5F9;margin-top:6px;overflow:hidden;">
                  <div style="height:100%;width:{bar_width:.1f}%;border-radius:999px;background:{bar_grad};"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            shap_list = item.get("shap") or []
            if shap_list:
                chips = []
                for f in shap_list[:4]:
                    up = f["direction"] == "increases_risk"
                    cls = "cr-shap-up" if up else "cr-shap-down"
                    arrow = "↑" if up else "↓"
                    sign = "+" if f["impact_pct"] > 0 else ""
                    chips.append(
                        f"<span class='cr-shap {cls}'>{arrow} {html.escape(f['feature'])} ({sign}{f['impact_pct']:.1f}%)</span>"
                    )
                st.markdown(
                    "<div style='margin-top:12px;padding-top:10px;border-top:1px solid #F1F5F9;'>"
                    "<div style='font-size:12px;color:#64748B;margin-bottom:4px;'>Key Drivers (SHAP Impact)</div>"
                    + "".join(chips)
                    + "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Sample data — evaluasi pemohon baru untuk melihat SHAP explanation.")

        with right_col:
            r1, r2 = st.columns(2)
            r1.markdown(f"<div class='cr-stat'><small>Requested Amount</small><b>${item['amount']:,.0f}</b></div>", unsafe_allow_html=True)
            r2.markdown(f"<div class='cr-stat'><small>Annual Income</small><b>${item['income']:,.0f}</b></div>", unsafe_allow_html=True)
            r3, r4 = st.columns(2)
            r3.markdown(f"<div class='cr-stat' style='margin-top:8px;'><small>LTI Ratio</small><b style='color:#0F766E;'>{item['lti']:.1f}%</b></div>", unsafe_allow_html=True)
            r4.markdown(f"<div class='cr-stat' style='margin-top:8px;'><small>Interest Rate</small><b>{item['rate']:.1f}%</b></div>", unsafe_allow_html=True)


def main() -> None:
    inject_styles()
    risk_engine.init_db()
    bundle = get_model_bundle()
    global_factors = risk_engine.compute_global_importances(bundle["model"], bundle["feature_columns"])

    st.markdown("<h1 style='margin-bottom:0.2rem;'>Credit Risk Assessment</h1>", unsafe_allow_html=True)
    st.markdown("<hr style='margin-top:0.4rem;margin-bottom:1.5rem;border-color:#E5E7EB;'>", unsafe_allow_html=True)

    history = risk_engine.fetch_history()
    if "selected_id" not in st.session_state:
        st.session_state["selected_id"] = history[0]["id"] if history else None

    col_form, col_main = st.columns([3.3, 6.7], gap="large")

    with col_form:
        with st.container(border=True):
            st.subheader("New Applicant Evaluation")
            applicant_name = st.text_input("Applicant Name", placeholder="e.g. Sarah Jenkins")

            c1, c2 = st.columns(2)
            age = c1.number_input("Age", min_value=18, max_value=100, value=28, step=1)
            income = c2.number_input("Annual Income (USD)", min_value=1.0, value=55000.0, step=500.0)

            c3, c4 = st.columns(2)
            emp_len = c3.number_input("Employment Length", min_value=0.0, max_value=80.0, value=4.0, step=0.5)
            cred_len = c4.number_input("Credit History", min_value=0, max_value=80, value=5, step=1)

            c5, c6 = st.columns(2)
            home = c5.selectbox("Home Ownership", HOMES)
            prior_default = c6.selectbox("Prior Default", ["No", "Yes"])

            c7, c8 = st.columns(2)
            intent = c7.selectbox("Loan Intent", INTENTS)
            grade = c8.selectbox("Loan Grade", GRADES, index=1)

            c9, c10 = st.columns(2)
            amount = c9.number_input("Loan Amount (USD)", min_value=1.0, value=10000.0, step=500.0)
            rate = c10.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=11.0, step=0.1)

            lti_preview = (amount / income) * 100.0 if income > 0 else 0.0
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;padding:9px 14px;"
                f"border:1px solid #E2E8F0;border-radius:8px;background:#F8F8F6;margin:6px 0 12px 0;font-size:14px;'>"
                f"<span style='color:#64748B;'>Loan-to-Income Ratio:</span>"
                f"<b style='color:#0F172A;'>{lti_preview:.1f}%</b></div>",
                unsafe_allow_html=True,
            )

            if st.button("Evaluate & Add to List", type="primary", use_container_width=True):
                if not applicant_name.strip():
                    st.error("Applicant Name wajib diisi.")
                else:
                    payload = {
                        "applicant_name": applicant_name.strip(),
                        "person_age": age,
                        "person_income": income,
                        "person_emp_length": emp_len,
                        "cb_person_cred_hist_length": cred_len,
                        "person_home_ownership": home,
                        "cb_person_default_on_file": prior_default,
                        "loan_intent": intent,
                        "loan_grade": grade,
                        "loan_amnt": amount,
                        "loan_int_rate": rate,
                    }
                    try:
                        res = risk_engine.evaluate_applicant(payload, bundle)
                        st.session_state["selected_id"] = res["id"]
                        st.rerun()
                    except (ValueError, TypeError) as exc:
                        st.error(f"Gagal mengevaluasi: {exc}")

    active_item = next((h for h in history if h["id"] == st.session_state.get("selected_id")), None)
    if active_item is None and history:
        active_item = history[0]
        st.session_state["selected_id"] = active_item["id"]

    with col_main:
        render_result_banner(active_item)

        row1_a, row1_b = st.columns(2, gap="medium")
        with row1_a:
            with st.container(border=True):
                st.markdown("**Default Rate by Loan Grade (A–G)**")
                st.plotly_chart(build_grade_chart(history), use_container_width=True, config={"displayModeBar": False})

        with row1_b:
            with st.container(border=True):
                h_col, t_col = st.columns([1.2, 1.3])
                h_col.markdown("**Key Risk Factors**")
                has_shap = bool(active_item and active_item.get("shap"))
                options = ["Global Model", "Applicant SHAP"] if has_shap else ["Global Model"]
                default_idx = 1 if has_shap else 0
                mode = t_col.radio("View", options, index=default_idx, horizontal=True, label_visibility="collapsed")
                st.plotly_chart(build_risk_chart(global_factors, active_item, mode), use_container_width=True, config={"displayModeBar": False})

        row2_a, row2_b = st.columns(2, gap="medium")
        with row2_a:
            with st.container(border=True):
                st.markdown("**Loan Purpose & Risk Mix**")
                st.plotly_chart(build_purpose_mix_chart(history), use_container_width=True, config={"displayModeBar": False})

        with row2_b:
            with st.container(border=True):
                st.markdown("**Default Rate by Home Ownership**")
                st.plotly_chart(build_home_ownership_chart(history), use_container_width=True, config={"displayModeBar": False})

    # History section
    with st.container(border=True):
        top_l, top_r1, top_r2, top_r3 = st.columns([3.0, 2.2, 1.1, 1.0])
        top_l.subheader(f"Evaluated Applicants History ({len(history)})")
        query = top_r1.text_input("Filter", placeholder="Cari nama, tujuan, atau status…", label_visibility="collapsed")

        filtered = [
            h for h in history
            if not query.strip()
            or any(
                query.strip().lower() in str(val).lower()
                for val in (h["name"], h["purpose"], h["grade"], h["home"], "approved low risk" if h["ok"] else "high risk declined")
            )
        ]

        df_export = pd.DataFrame(
            [
                {
                    "Applicant Name": h["name"],
                    "Loan Purpose": h["purpose"],
                    "Home Ownership": h["home"],
                    "Loan Amount (USD)": h["amount"],
                    "Annual Income (USD)": h["income"],
                    "Interest Rate (%)": h["rate"],
                    "LTI Ratio (%)": round(h["lti"], 2),
                    "Grade": h["grade"],
                    "Default Prob (%)": round(h["prob"], 2),
                    "Decision": "Approved" if h["ok"] else "High Risk",
                }
                for h in filtered
            ]
        )

        top_r2.download_button(
            "Export CSV",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name="credit-risk-history.csv",
            mime="text/csv",
            disabled=len(filtered) == 0,
            use_container_width=True,
        )
        if top_r3.button("Clear List", use_container_width=True):
            risk_engine.clear_evaluations()
            st.session_state["selected_id"] = None
            st.rerun()

        if filtered:
            options_map = {h["id"]: f"#{h['id']} — {h['name']} ({h['purpose']}, {h['prob']:.1f}%)" for h in filtered}
            current_id = st.session_state.get("selected_id")
            ids = list(options_map.keys())
            sel_idx = ids.index(current_id) if current_id in ids else 0
            chosen_id = st.selectbox(
                "Inspect Applicant in Banner",
                options=ids,
                index=sel_idx,
                format_func=lambda i: options_map[i],
            )
            if chosen_id != current_id:
                st.session_state["selected_id"] = chosen_id
                st.rerun()

            st.dataframe(
                df_export[["Applicant Name", "Loan Purpose", "Loan Amount (USD)", "LTI Ratio (%)", "Grade", "Default Prob (%)", "Decision"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada data pemohon yang sesuai.")


if __name__ == "__main__":
    main()
