from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

from src.conclusion_generator import generate_conclusion
from src.debate_agent import PersonaDebateAgent
from src.debate_analyzer import analyze_debate
from src.debate_manager import DebateManager
from src.document_loader import extract_from_upload, extract_from_url
from src.emotion_classifier import EMOTION_LABELS, EMOTION_ZH, get_default_emotion_classifier
from src.evaluator import evaluate_debate, verify_final_state
from src.io_utils import read_json, write_json
from src.llm_client import is_llm_available
from src.report_generator import generate_report
from src.similarity_analyzer import similarity_matrix
from src.transformer_emotion_classifier import TransformerEmotionClassifier


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "outputs" / "reports"
LOG_DIR = BASE_DIR / "outputs" / "debate_logs"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
MAX_SOURCE_CHARS = 12000
AGENT_COLORS = ["#5f63d8", "#d96c75", "#d58a35", "#3c9b82", "#8a64c7", "#4c8fc7"]
SVG_SEAT_POSITIONS = {
    2: [(190, 255), (490, 255)],
    3: [(340, 105), (185, 395), (495, 395)],
    4: [(340, 100), (150, 282), (340, 430), (530, 282)],
    5: [(340, 95), (165, 210), (210, 420), (470, 420), (515, 210)],
    6: [(340, 95), (165, 190), (165, 385), (340, 435), (515, 385), (515, 190)],
}
STAGE_ZH = {
    "opening": "开场陈述",
    "rebuttal": "观点交锋",
    "synthesis": "综合归纳",
    "follow_up": "追问回应",
}


st.set_page_config(
    page_title="RoundTable AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
    :root {
        --ink: #17213a;
        --muted: #667085;
        --brand: #6157e8;
        --brand-dark: #352d91;
        --surface: #ffffff;
        --line: #e6e8f0;
    }
    .stApp {
        background:
            radial-gradient(circle at 78% 8%, rgba(151, 137, 255, .12), transparent 28%),
            linear-gradient(180deg, #f8f9fd 0%, #f3f5fa 100%);
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fbfbfe 0%, #f1f3f9 100%);
        border-right: 1px solid #dfe3ee;
    }
    [data-testid="stSidebar"] * { color: #151b2d !important; }
    [data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {
        color: #151b2d !important; background: #ffffff !important;
    }
    [data-testid="stSidebar"] div[data-testid="stExpander"] {
        background: rgba(255,255,255,.78); border-color: #dfe3ee;
    }
    [data-testid="stSidebar"] div[data-testid="stExpander"] summary * { color: #151b2d !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"] > div {
        background: #ffffff !important; border-color: #d7dce8 !important;
    }
    [data-testid="stMainBlockContainer"] label p,
    [data-testid="stMainBlockContainer"] [role="tab"] p { color: #39425b !important; }
    [data-testid="stMainBlockContainer"] [aria-selected="true"] p { color: #463db3 !important; }
    .block-container { max-width: 1480px; padding-top: 1.4rem; padding-bottom: 4rem; }
    .hero {
        position: relative; overflow: hidden; padding: 2.25rem 2.45rem;
        border-radius: 24px;
        color: white;
        background:
            radial-gradient(circle at 82% 18%, rgba(156, 146, 255, .42), transparent 24%),
            radial-gradient(circle at 8% 84%, rgba(62, 191, 164, .25), transparent 23%),
            linear-gradient(125deg, #11182f 0%, #312a82 52%, #6a5af0 100%);
        box-shadow: 0 22px 50px rgba(35, 32, 96, .22);
        margin-bottom: 1.2rem;
    }
    .hero::before {
        content: ""; position: absolute; inset: 0; opacity: .18;
        background-image:
            linear-gradient(rgba(255,255,255,.28) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.28) 1px, transparent 1px);
        background-size: 42px 42px;
        mask-image: linear-gradient(90deg, transparent, #000 25%, #000 80%, transparent);
    }
    .hero-grid { position: relative; z-index: 1; display: grid; grid-template-columns: 1.35fr .75fr; gap: 1.25rem; align-items: center; }
    .hero h1 { margin: 0 0 .55rem 0; font-size: 2.45rem; letter-spacing: -.04em; }
    .hero p { max-width: 860px; margin: 0; opacity: .86; font-size: 1.05rem; line-height: 1.75; }
    .hero-panel {
        border: 1px solid rgba(255,255,255,.20); border-radius: 22px; padding: 1.05rem;
        background: rgba(255,255,255,.10); box-shadow: inset 0 1px 0 rgba(255,255,255,.22);
        backdrop-filter: blur(10px);
    }
    .hero-panel-title { color: rgba(255,255,255,.88); font-size: .82rem; font-weight: 750; margin-bottom: .75rem; }
    .hero-stat {
        display: flex; align-items: center; justify-content: space-between; gap: .85rem;
        padding: .72rem .8rem; margin: .45rem 0; border-radius: 14px;
        background: rgba(255,255,255,.12); color: rgba(255,255,255,.90);
    }
    .hero-stat strong { font-size: 1rem; color: #ffffff; }
    .feature-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem; margin: .25rem 0 1.25rem; }
    .feature-card {
        position: relative; overflow: hidden; min-height: 112px; padding: 1rem 1.05rem;
        border: 1px solid rgba(218,222,235,.9); border-radius: 18px;
        background: rgba(255,255,255,.86); box-shadow: 0 11px 30px rgba(23,33,58,.06);
    }
    .feature-card::after {
        content: ""; position: absolute; right: -28px; top: -30px; width: 92px; height: 92px;
        border-radius: 50%; background: var(--card-glow, rgba(97,87,232,.10));
    }
    .feature-icon {
        width: 34px; height: 34px; display: grid; place-items: center; margin-bottom: .62rem;
        border-radius: 12px; color: white; font-weight: 850; background: var(--card-color, #6157e8);
        box-shadow: 0 8px 18px rgba(58,62,130,.18);
    }
    .feature-title { color: #202740; font-weight: 850; margin-bottom: .28rem; }
    .feature-text { color: #6b7280; line-height: 1.58; font-size: .82rem; }
    .section-intro {
        margin: .55rem 0 1rem; padding: 1.05rem 1.15rem;
        border: 1px solid rgba(218,222,235,.95); border-radius: 18px;
        background: linear-gradient(135deg, rgba(255,255,255,.92), rgba(246,247,253,.88));
        box-shadow: 0 9px 24px rgba(24,36,70,.045);
    }
    .section-intro-title { color: #202740; font-size: 1.08rem; font-weight: 850; margin-bottom: .2rem; }
    .section-intro-text { color: #6d7487; line-height: 1.7; font-size: .9rem; }
    .eyebrow { text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 700; opacity: .7; }
    .card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 7px 24px rgba(20, 30, 70, .05);
        margin-bottom: .9rem;
    }
    .conclusion-card {
        border: 1px solid #cec9ff;
        background: linear-gradient(135deg, #f9f8ff 0%, #eeecff 100%);
        border-radius: 20px;
        padding: 1.5rem 1.7rem;
        box-shadow: 0 12px 30px rgba(70, 60, 160, .10);
        margin: .7rem 0 1.2rem 0;
    }
    .conclusion-card h3 { color: var(--brand-dark); margin: .35rem 0 .65rem; }
    .conclusion-card p { line-height: 1.8; margin: 0; }
    .recommended-position {
        display: flex; gap: .8rem; align-items: flex-start; margin: .75rem 0 1.15rem;
        padding: 1rem 1.15rem; border: 1px solid #dad7ff; border-radius: 16px;
        background: white; box-shadow: 0 7px 20px rgba(57, 48, 145, .06);
    }
    .recommended-position .label {
        flex: 0 0 auto; color: #5147c4; background: #eeecff; border-radius: 999px;
        padding: .25rem .62rem; font-size: .76rem; font-weight: 750;
    }
    .recommended-position .text { line-height: 1.75; font-weight: 600; color: #252c43; }
    .decision-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; margin: .5rem 0 1rem; }
    .decision-column {
        min-height: 100%; background: white; border: 1px solid var(--line);
        border-radius: 18px; padding: 1.05rem; box-shadow: 0 7px 22px rgba(20, 30, 70, .05);
    }
    .decision-column.conditions { border-top: 4px solid #5c6ce8; }
    .decision-column.actions { border-top: 4px solid #2da77a; }
    .decision-column.unresolved { border-top: 4px solid #e28a4b; }
    .decision-title { color: #222a43; font-size: .95rem; font-weight: 800; margin-bottom: .7rem; }
    .decision-item {
        position: relative; margin: .48rem 0; padding: .62rem .72rem .62rem 1.55rem;
        border-radius: 12px; background: #f7f8fc; color: #3c445c; line-height: 1.6;
        font-size: .88rem;
    }
    .decision-item::before {
        content: ""; position: absolute; left: .68rem; top: 1.05rem; width: 6px; height: 6px;
        border-radius: 50%; background: #7c72e8;
    }
    .pill {
        display: inline-block; background: #eceafe; color: #4037a4;
        border-radius: 999px; padding: .24rem .64rem; margin: .12rem .16rem .12rem 0;
        font-size: .78rem; font-weight: 650;
    }
    .speech-meta { color: #6b7280; font-size: .8rem; }
    .roundtable-shell {
        display: grid; grid-template-columns: minmax(420px, .9fr) minmax(480px, 1.15fr);
        gap: 1rem; margin: .7rem 0 1.25rem;
    }
    .roundtable-scene, .dialogue-panel {
        position: relative; overflow: hidden; background: rgba(255,255,255,.92);
        border: 1px solid var(--line); border-radius: 24px;
        box-shadow: 0 16px 42px rgba(28, 38, 80, .08);
    }
    .roundtable-scene {
        min-height: 700px;
        background:
            radial-gradient(circle at 22% 22%, rgba(92, 108, 232, .12), transparent 28%),
            radial-gradient(circle at 80% 70%, rgba(45, 167, 122, .10), transparent 24%),
            linear-gradient(150deg, #fcfcff 0%, #f2f4fb 100%);
    }
    .scene-header, .dialogue-header {
        position: absolute; z-index: 8; top: 0; left: 0; right: 0;
        display: flex; justify-content: space-between; gap: .6rem; align-items: center;
        padding: 1rem 1.15rem; border-bottom: 1px solid rgba(221,225,236,.85);
        background: rgba(255,255,255,.82); backdrop-filter: blur(12px);
    }
    .scene-kicker { color: #6d63da; font-size: .7rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
    .scene-title { color: #202740; font-size: .96rem; font-weight: 800; margin-top: .13rem; }
    .scene-badge {
        color: #4c43b5; background: #eeecff; border-radius: 999px; padding: .3rem .62rem;
        font-size: .72rem; font-weight: 750; white-space: nowrap;
    }
    .svg-stage {
        position: absolute; inset: 74px 0 0; display: flex; align-items: center; justify-content: center;
        padding: .25rem .25rem 9.2rem;
    }
    .meeting-svg { width: 100%; max-width: 780px; height: 100%; min-height: 500px; }
    .participant-legend {
        position: absolute; left: 1rem; right: 1rem; bottom: 1rem; z-index: 7;
        display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .55rem;
    }
    .participant-card {
        display: grid; grid-template-columns: 34px 1fr; gap: .55rem; align-items: center;
        padding: .56rem .62rem; border-radius: 15px; border: 1px solid rgba(218,222,235,.95);
        background: rgba(255,255,255,.92); box-shadow: 0 8px 22px rgba(29,41,71,.07);
        backdrop-filter: blur(10px);
    }
    .participant-id {
        width: 34px; height: 34px; display: grid; place-items: center; color: #fff;
        border-radius: 12px; background: var(--agent-color); font-size: .78rem; font-weight: 850;
    }
    .participant-name {
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        color: #202740; font-size: .78rem; font-weight: 850;
    }
    .participant-emotion {
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        color: #7b8499; font-size: .68rem; margin-top: .08rem;
    }
    .dialogue-panel { min-height: 660px; }
    .dialogue-scroll {
        position: absolute; top: 73px; bottom: 0; left: 0; right: 0; overflow-y: auto;
        padding: 1rem 1.05rem 1.2rem;
        background: linear-gradient(180deg, #fafbfe 0%, #f4f6fb 100%);
    }
    .dialogue-message { display: grid; grid-template-columns: 38px 1fr; gap: .65rem; margin: .2rem 0 .92rem; align-items: start; }
    .dialogue-avatar {
        width: 38px; height: 38px; display: grid; place-items: center; color: white;
        border-radius: 50%; background: var(--agent-color); font-size: .76rem; font-weight: 850;
        box-shadow: 0 5px 13px rgba(42,49,83,.16);
    }
    .dialogue-name { color: #293149; font-size: .78rem; font-weight: 800; }
    .dialogue-meta { margin-left: .36rem; color: #8b92a5; font-size: .66rem; font-weight: 600; }
    .dialogue-bubble {
        position: relative; margin-top: .32rem; padding: .75rem .85rem; color: #394158;
        border: 1px solid #e1e4ed; border-left: 4px solid var(--agent-color);
        border-radius: 5px 15px 15px 15px; background: white; line-height: 1.72;
        font-size: .86rem; box-shadow: 0 6px 17px rgba(31,40,80,.045);
    }
    .dialogue-tags { display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .5rem; }
    .dialogue-tag { color: #697189; background: #f1f3f8; border-radius: 999px; padding: .17rem .43rem; font-size: .62rem; font-weight: 650; }
    .followup-card {
        margin: 1.35rem 0 .8rem; padding: 1.1rem 1.2rem;
        border: 1px solid rgba(218,222,235,.95); border-radius: 20px;
        background:
            radial-gradient(circle at 92% 15%, rgba(97,87,232,.10), transparent 22%),
            linear-gradient(135deg, #ffffff 0%, #f7f8fd 100%);
        box-shadow: 0 12px 30px rgba(23,33,58,.055);
    }
    .followup-title { color: #17213a; font-size: 1.15rem; font-weight: 900; margin-bottom: .16rem; }
    .followup-text { color: #737b91; font-size: .88rem; line-height: 1.65; }
    div[data-testid="stForm"] {
        border: 0 !important; padding: 0 !important; background: transparent !important;
    }
    div[data-testid="stForm"] div[data-testid="stSelectbox"] label p,
    div[data-testid="stForm"] div[data-testid="stTextInput"] label p {
        color: #39425b !important; font-weight: 750;
    }
    div[data-testid="stForm"] div[data-testid="stButton"] > button,
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button {
        min-height: 42px;
    }
    @media (max-width: 1100px) {
        .roundtable-shell { grid-template-columns: 1fr; }
        .feature-grid { grid-template-columns: repeat(2, 1fr); }
        .hero-grid { grid-template-columns: 1fr; }
        .roundtable-scene, .dialogue-panel { min-height: 680px; }
    }
    @media (max-width: 760px) {
        .decision-grid { grid-template-columns: 1fr; }
        .feature-grid { grid-template-columns: 1fr; }
        .roundtable-scene { min-height: 720px; }
        .participant-legend { grid-template-columns: 1fr; }
        .meeting-svg { min-height: 440px; }
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--line); padding: .9rem 1rem;
        border-radius: 16px; box-shadow: 0 5px 18px rgba(20, 30, 70, .04);
    }
    div[data-testid="stExpander"] { background: white; border-radius: 14px; border-color: var(--line); }
    div.stButton > button, div.stDownloadButton > button { border-radius: 12px; font-weight: 650; }
    div[data-testid="stChatMessage"] {
        background: white; border: 1px solid var(--line); border-radius: 16px; padding: .25rem .6rem;
    }
    #MainMenu, footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


def load_agents(
    path: str | Path,
    use_llm: bool = False,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
    limit: int = 4,
) -> list[PersonaDebateAgent]:
    raw = read_json(path)
    return [
        PersonaDebateAgent.from_config(item, use_llm=use_llm, provider=provider, model=model)
        for item in raw[:limit]
    ]


@st.cache_resource(show_spinner=False)
def load_transformer_classifier(model_dir: str) -> TransformerEmotionClassifier:
    return TransformerEmotionClassifier(model_dir)


def select_emotion_classifier(backend: str, transformer_dir: str):
    if backend == "Transformer":
        classifier = load_transformer_classifier(transformer_dir)
        if classifier.available:
            st.session_state.pop("transformer_load_error", None)
            return classifier
        st.session_state["transformer_load_error"] = str(classifier.load_error)
        st.sidebar.caption("Transformer 当前不可用，已自动回退到轻量情绪模型。")
    return get_default_emotion_classifier()


def save_artifacts(
    debate_result: dict,
    analysis: dict,
    scores: dict,
    conclusion: dict,
    report: str,
) -> tuple[Path, Path]:
    safe = "".join(ch for ch in debate_result["topic"] if ch.isalnum() or ch in "-_")[:40] or "roundtable"
    log_path = LOG_DIR / f"{safe}.json"
    report_path = REPORT_DIR / f"{safe}.md"
    write_json(log_path, {
        "debate": debate_result,
        "analysis": analysis,
        "scores": scores,
        "conclusion": conclusion,
    })
    report_path.write_text(report, encoding="utf-8")
    return log_path, report_path


def render_hero() -> None:
    st.markdown(
        """
<div class="hero">
  <div class="hero-grid">
    <div>
      <div class="eyebrow">Emotion-aware Multi-Agent Deliberation</div>
      <h1>虚拟圆桌议题讨论系统</h1>
      <p>输入社会议题与资料，由多位具有不同 Persona 的虚拟参与者展开多轮讨论。
      系统持续识别情绪、立场和交锋关系，并给出可追溯的最终讨论结论。</p>
    </div>
    <div class="hero-panel">
      <div class="hero-panel-title">Demo workflow</div>
      <div class="hero-stat"><span>情绪主模型</span><strong>MacBERT</strong></div>
      <div class="hero-stat"><span>Agent 数量</span><strong>2-6 位</strong></div>
      <div class="hero-stat"><span>讨论分析</span><strong>观点 / 论据 / 交锋</strong></div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_feature_cards() -> None:
    st.markdown(
        """
<div class="feature-grid">
  <div class="feature-card" style="--card-color:#6157e8;--card-glow:rgba(97,87,232,.16)">
    <div class="feature-icon">E</div>
    <div class="feature-title">情绪识别</div>
    <div class="feature-text">使用 SMP2020-EWECT 训练的中文六分类情绪模型，跟踪每条发言的情绪变化。</div>
  </div>
  <div class="feature-card" style="--card-color:#2da77a;--card-glow:rgba(45,167,122,.15)">
    <div class="feature-icon">A</div>
    <div class="feature-title">多 Agent 圆桌</div>
    <div class="feature-text">不同 Persona 围绕同一议题分阶段发言，形成开场、交锋和综合归纳。</div>
  </div>
  <div class="feature-card" style="--card-color:#d58a35;--card-glow:rgba(213,138,53,.16)">
    <div class="feature-icon">G</div>
    <div class="feature-title">交锋关系图</div>
    <div class="feature-text">抽取观点、论据、反驳和回应对象，区分共同关注、共识和核心分歧。</div>
  </div>
  <div class="feature-card" style="--card-color:#4c8fc7;--card-glow:rgba(76,143,199,.16)">
    <div class="feature-icon">R</div>
    <div class="feature-title">结构化报告</div>
    <div class="feature-text">生成最终建议立场、实施条件、行动项、未决问题和 Markdown 分析报告。</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_pills(items: list[str]) -> None:
    if not items:
        st.caption("暂无")
        return
    st.markdown("".join(f'<span class="pill">{escape(str(item))}</span>' for item in items), unsafe_allow_html=True)


def render_decision_column(title: str, items: list[str], css_class: str, empty_text: str) -> str:
    values = items or [empty_text]
    body = "".join(f'<div class="decision-item">{escape(str(item))}</div>' for item in values)
    return f'<div class="decision-column {css_class}"><div class="decision-title">{title}</div>{body}</div>'


def render_conclusion_card(conclusion: dict) -> None:
    if not conclusion:
        st.info("完成一次圆桌讨论后，这里会生成总结性言论与行动建议。")
        return
    st.markdown(
        f"""
<div class="conclusion-card">
  <div class="eyebrow" style="color:#4037a4;opacity:1">Executive conclusion</div>
  <h3>{escape(conclusion.get("headline", "讨论最终结论"))}</h3>
  <p>{escape(conclusion.get("final_summary", ""))}</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
<div class="recommended-position">
  <span class="label">建议立场</span>
  <span class="text">{escape(conclusion.get("recommended_position", ""))}</span>
</div>
<div class="decision-grid">
  {render_decision_column("实施条件", conclusion.get("conditions", []), "conditions", "暂无额外实施条件。")}
  {render_decision_column("行动建议", conclusion.get("action_items", []), "actions", "暂无进一步行动建议。")}
  {render_decision_column("仍未解决", conclusion.get("unresolved_questions", []), "unresolved", "当前没有明显未决问题。")}
</div>
""",
        unsafe_allow_html=True,
    )
    st.caption(conclusion.get("confidence_note", ""))


def short_text(text: str, max_chars: int) -> str:
    value = str(text or "")
    return value if len(value) <= max_chars else value[: max_chars - 1] + "…"


def agent_color(agent_id: str, index: int = 0) -> str:
    if agent_id:
        color_index = sum(ord(char) for char in agent_id) % len(AGENT_COLORS)
        return AGENT_COLORS[color_index]
    return AGENT_COLORS[index % len(AGENT_COLORS)]


def speech_round_label(speech: dict) -> str:
    round_value = speech.get("round", "")
    if isinstance(round_value, int):
        return f"第 {round_value} 轮"
    return str(round_value or "追问")


def filter_speeches_by_round(speeches: list[dict], selected_round: str) -> list[dict]:
    if selected_round == "全部对话":
        return speeches
    if selected_round == "追问回应":
        return [speech for speech in speeches if not isinstance(speech.get("round"), int)]
    try:
        round_id = int(selected_round.replace("第 ", "").replace(" 轮", ""))
    except ValueError:
        return speeches
    return [speech for speech in speeches if speech.get("round") == round_id]


def render_meeting_svg(agents: list[dict], latest_emotions: dict, topic: str) -> str:
    positions = SVG_SEAT_POSITIONS.get(len(agents), SVG_SEAT_POSITIONS[6])
    participant_layers = []
    for index, agent in enumerate(agents):
        x, y = positions[min(index, len(positions) - 1)]
        color = agent_color(agent.get("agent_id", ""), index)
        agent_id = escape(short_text(agent.get("agent_id", str(index + 1)), 2))
        participant_layers.append(
            f"""
<g transform="translate({x} {y})">
  <ellipse cx="0" cy="42" rx="38" ry="12" fill="#202945" opacity=".13"/>
  <rect x="-34" y="12" width="68" height="54" rx="24" fill="{color}" opacity=".96"/>
  <path d="M-24 45 Q0 66 24 45 L24 66 Q0 80 -24 66 Z" fill="#4d566f" opacity=".9"/>
  <circle cx="0" cy="-10" r="25" fill="#ffe0c5"/>
  <path d="M-23 -10 C-18 -36 20 -35 25 -8 C10 -17 -6 -19 -23 -10Z" fill="#243047"/>
  <circle cx="-8" cy="-7" r="2.4" fill="#293149"/>
  <circle cx="8" cy="-7" r="2.4" fill="#293149"/>
  <path d="M-7 6 Q0 11 7 6" stroke="#b07062" stroke-width="2" fill="none" stroke-linecap="round"/>
  <circle cx="24" cy="-26" r="15" fill="{color}" stroke="#fff" stroke-width="4"/>
  <text x="24" y="-21" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#fff" font-weight="800">{agent_id}</text>
</g>
"""
        )

    topic_text = escape(short_text(topic, 14))
    return f"""
<svg class="meeting-svg" viewBox="40 50 600 460" role="img" aria-label="虚拟圆桌会议插画">
  <defs>
    <linearGradient id="roomBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#eef2fb"/>
    </linearGradient>
    <linearGradient id="tableTop" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ffd9a5"/>
      <stop offset="55%" stop-color="#eeb272"/>
      <stop offset="100%" stop-color="#c98150"/>
    </linearGradient>
    <linearGradient id="tableSide" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#bf7b4f"/>
      <stop offset="100%" stop-color="#8e5439"/>
    </linearGradient>
    <filter id="softShadow" x="-30%" y="-30%" width="160%" height="170%">
      <feDropShadow dx="0" dy="9" stdDeviation="8" flood-color="#1d2947" flood-opacity=".15"/>
    </filter>
    <filter id="tableShadow" x="-20%" y="-20%" width="140%" height="150%">
      <feDropShadow dx="0" dy="18" stdDeviation="14" flood-color="#593a2f" flood-opacity=".22"/>
    </filter>
  </defs>
  <rect width="680" height="520" rx="26" fill="url(#roomBg)"/>
  <path d="M44 92 H255" stroke="#e1e6f1" stroke-width="12" stroke-linecap="round" opacity=".75"/>
  <path d="M430 92 H620" stroke="#e1e6f1" stroke-width="12" stroke-linecap="round" opacity=".75"/>
  <rect x="70" y="112" width="120" height="58" rx="16" fill="#ffffff" stroke="#dce2ef"/>
  <path d="M92 144 L118 130 L145 150 L166 124" stroke="#6157e8" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="486" y="116" width="92" height="88" rx="18" fill="#ffffff" stroke="#dce2ef"/>
  <path d="M508 148 H558 M508 171 H548" stroke="#aab2c5" stroke-width="7" stroke-linecap="round"/>
  <ellipse cx="340" cy="410" rx="252" ry="62" fill="#dfe5f2" opacity=".65"/>
  <ellipse cx="340" cy="302" rx="210" ry="132" fill="#202945" opacity=".12"/>
  <path d="M155 295 C170 395 510 395 525 295 L525 328 C510 438 170 438 155 328Z" fill="url(#tableSide)" opacity=".96" filter="url(#tableShadow)"/>
  <ellipse cx="340" cy="292" rx="205" ry="126" fill="url(#tableTop)" stroke="#b97850" stroke-width="8"/>
  <ellipse cx="340" cy="292" rx="158" ry="91" fill="none" stroke="#fff1d9" stroke-width="4" opacity=".58"/>
  <rect x="245" y="262" width="190" height="66" rx="22" fill="#fff0d8" stroke="#d59a62" opacity=".94"/>
  <text x="340" y="288" text-anchor="middle" font-family="Microsoft YaHei, Arial, sans-serif" font-size="14" fill="#6a442d" font-weight="800">{topic_text}</text>
  <text x="340" y="310" text-anchor="middle" font-family="Microsoft YaHei, Arial, sans-serif" font-size="12" fill="#8a5c3f">RoundTable AI</text>
  {''.join(participant_layers)}
</svg>
"""


def render_participant_legend(agents: list[dict], latest_emotions: dict) -> str:
    items = []
    for index, agent in enumerate(agents):
        color = agent_color(agent.get("agent_id", ""), index)
        agent_id = escape(short_text(agent.get("agent_id", str(index + 1)), 2))
        role = escape(short_text(agent.get("role_name", agent.get("user_id", "Agent")), 11))
        emotion = latest_emotions.get(agent.get("agent_id"), {})
        emotion_text = escape(short_text(emotion.get("label_zh", "等待发言"), 12))
        items.append(
            f"""
<div class="participant-card" style="--agent-color:{color}">
  <div class="participant-id">{agent_id}</div>
  <div>
    <div class="participant-name">{role}</div>
    <div class="participant-emotion">{emotion_text}</div>
  </div>
</div>
"""
        )
    return f'<div class="participant-legend">{"".join(items)}</div>'


def render_roundtable(result: dict, selected_round: str = "全部对话") -> None:
    agents = result.get("agents", [])
    all_speeches = result.get("speeches", [])
    speeches = filter_speeches_by_round(all_speeches, selected_round)
    latest_emotions = {}
    for speech in all_speeches:
        latest_emotions[speech.get("agent_id")] = speech.get("emotion", {})

    messages = []
    for index, speech in enumerate(speeches):
        color = agent_color(speech.get("agent_id", ""), index)
        emotion = speech.get("emotion", {})
        confidence = emotion.get("confidence")
        confidence_text = f"{float(confidence):.0%}" if isinstance(confidence, (float, int)) else "未提供"
        tags = [
            STAGE_ZH.get(speech.get("stage", ""), speech.get("stage", "讨论")),
            emotion.get("label_zh", emotion.get("label", "未知情绪")),
            f"情绪置信度 {confidence_text}",
        ]
        if speech.get("reply_to"):
            tags.append(f"回应 {speech['reply_to']}")
        tag_html = "".join(f'<span class="dialogue-tag">{escape(str(tag))}</span>' for tag in tags if tag)
        messages.append(
            f"""
<div class="dialogue-message" style="--agent-color:{color}">
  <div class="dialogue-avatar">{escape(speech.get("agent_id", str(index + 1)))}</div>
  <div>
    <div><span class="dialogue-name">{escape(speech.get("agent", "Agent"))}</span>
    <span class="dialogue-meta">{escape(speech_round_label(speech))}</span></div>
    <div class="dialogue-bubble">{escape(speech.get("content", ""))}</div>
    <div class="dialogue-tags">{tag_html}</div>
  </div>
</div>
"""
        )
    if not messages:
        messages.append('<div class="card">这一轮暂无发言。</div>')

    stage_text = escape(selected_round)
    meeting_svg = render_meeting_svg(agents, latest_emotions, result.get("topic", "圆桌议题"))
    participant_legend = render_participant_legend(agents, latest_emotions)
    st.markdown(
        f"""
<div class="roundtable-shell">
  <section class="roundtable-scene">
    <div class="scene-header">
      <div><div class="scene-kicker">Live roundtable</div><div class="scene-title">虚拟参与者席位</div></div>
      <span class="scene-badge">{len(agents)} 位参与者</span>
    </div>
    <div class="svg-stage">{meeting_svg}</div>
    {participant_legend}
  </section>
  <section class="dialogue-panel">
    <div class="dialogue-header">
      <div><div class="scene-kicker">Dialogue stream</div><div class="scene-title">圆桌对话记录</div></div>
      <span class="scene-badge">{stage_text}</span>
    </div>
    <div class="dialogue-scroll">{''.join(messages)}</div>
  </section>
</div>
""",
        unsafe_allow_html=True,
    )


def render_state_block(states: dict) -> None:
    rows = []
    for key in ["belief", "goal", "value", "stance", "emotion", "communication"]:
        value = states.get(key, {})
        if isinstance(value, dict):
            rows.append({
                "维度": key,
                "状态": value.get("state", ""),
                "证据": value.get("evidence", ""),
                "置信度": value.get("confidence", ""),
            })
        else:
            rows.append({"维度": key, "状态": value, "证据": "", "置信度": ""})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_scores(scores: dict) -> None:
    df = pd.DataFrame(scores).T.reset_index(names="Agent")
    st.dataframe(df, use_container_width=True, hide_index=True)
    dimensions = [
        "argument", "source", "language", "clash", "persona_consistency",
        "state_consistency", "emotion_consistency", "emotion_stability",
    ]
    if px is not None and not df.empty and all(item in df.columns for item in dimensions):
        long_df = df.melt(id_vars="Agent", value_vars=dimensions, var_name="维度", value_name="分数")
        fig = px.line_polar(long_df, r="分数", theta="维度", color="Agent", line_close=True, range_r=[0, 10])
        fig.update_layout(margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)


def render_similarity_heatmap(speeches: list[dict]) -> None:
    agents, matrix = similarity_matrix(speeches)
    if not agents or not matrix:
        st.info("暂无足够发言用于计算相似度。")
        return
    df = pd.DataFrame(matrix, index=agents, columns=agents)
    if px is not None:
        fig = px.imshow(df, text_auto=True, color_continuous_scale="Purples", zmin=0, zmax=1, aspect="auto")
        fig.update_layout(height=420, margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)


def render_emotion_trajectories(trajectories: dict) -> None:
    rows = [point for values in trajectories.values() for point in values if point.get("round") != 0]
    if not rows:
        st.info("暂无情绪轨迹。")
        return
    df = pd.DataFrame(rows)
    if px is not None:
        numeric = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
        chart_df = df[df["round"].apply(lambda value: isinstance(value, int))].copy()
        chart_df["emotion_id"] = chart_df["label"].map(numeric)
        fig = px.line(chart_df, x="round", y="emotion_id", color="agent", markers=True, hover_data=["label", "confidence"])
        fig.update_yaxes(tickmode="array", tickvals=list(numeric.values()), ticktext=[EMOTION_ZH[label] for label in numeric])
        fig.update_layout(height=430, yaxis_title="情绪", xaxis_title="讨论轮次", margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df[["agent", "round", "stage", "label", "label_zh", "confidence", "source"]], use_container_width=True, hide_index=True)


def render_emotion_distribution(analysis: dict) -> None:
    distribution = analysis.get("emotion_distribution", {})
    if not distribution:
        st.info("暂无情绪分布。")
        return
    df = pd.DataFrame([{"情绪": EMOTION_ZH.get(label, label), "数量": count} for label, count in distribution.items()])
    if px is not None:
        fig = px.bar(df, x="情绪", y="数量", color="情绪", text="数量", color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(showlegend=False, height=340, margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


def load_cases() -> list[dict]:
    path = BASE_DIR / "data" / "cases.json"
    return read_json(path) if path.exists() else []


def trim_source_text(text: str) -> str:
    if len(text) <= MAX_SOURCE_CHARS:
        return text
    st.warning(f"资料较长，已从 {len(text)} 字符截断为前 {MAX_SOURCE_CHARS} 字符。")
    return text[:MAX_SOURCE_CHARS]


def update_session_result(
    manager: DebateManager,
    debate_result: dict,
    agent_num: int,
    rounds: int,
    use_llm: bool,
    provider: str,
    model: str,
) -> None:
    analysis = analyze_debate(debate_result)
    scores = evaluate_debate(debate_result, analysis)
    conclusion = generate_conclusion(debate_result, analysis, use_llm=use_llm, provider=provider, model=model)
    verification = verify_final_state(debate_result, analysis, scores, expected_agents=agent_num, expected_rounds=rounds)
    report = generate_report(debate_result, analysis, scores, conclusion)
    _, report_path = save_artifacts(debate_result, analysis, scores, conclusion, report)
    st.session_state.update({
        "debate_result": debate_result,
        "debate_manager": manager,
        "analysis": analysis,
        "scores": scores,
        "conclusion": conclusion,
        "verification": verification,
        "report": report,
        "report_path": str(report_path),
    })


render_hero()
render_feature_cards()

with st.sidebar:
    st.markdown("## 圆桌设置")
    scale_presets = {
        "双人交锋": (2, 3),
        "标准圆桌": (4, 3),
        "多元议事": (6, 4),
        "自由配置": (4, 3),
    }
    scale_mode = st.selectbox("讨论规模", list(scale_presets), index=1)
    preset_agents, preset_rounds = scale_presets[scale_mode]
    if scale_mode == "自由配置":
        agent_num = st.slider("参与者数量", 2, 6, preset_agents)
        rounds = st.slider("讨论轮数", 2, 8, preset_rounds)
    else:
        agent_num, rounds = preset_agents, preset_rounds
    st.caption(f"{agent_num} 位 Agent · {rounds} 轮 · 预计 {agent_num * rounds} 条发言")
    use_llm = st.toggle("启用 API 增强生成（可选）", value=False)
    with st.expander("高级设置"):
        provider = st.selectbox("API Provider", ["deepseek", "openai"], index=0)
        model = st.text_input("生成模型", value="deepseek-chat" if provider == "deepseek" else "gpt-4.1")
        agent_file = st.text_input("Agent 配置", value="data/demo_agents/manual_agents.json")
        emotion_backend = st.selectbox("情绪识别后端", ["Transformer", "轻量模型"])
        transformer_dir = st.text_input("Transformer 模型目录", value="models/emotion_transformer")
    if use_llm:
        api_ok, api_reason = is_llm_available(provider)
        if api_ok:
            st.success(f"API 已配置：{provider} / {model}")
        else:
            st.error(f"API 不可用，将回退到本地模板：{api_reason}")
    emotion_classifier = select_emotion_classifier(emotion_backend, transformer_dir)
    backend_name = (
        f"Transformer · {Path(transformer_dir).name}"
        if isinstance(emotion_classifier, TransformerEmotionClassifier)
        else f"轻量模型 · {getattr(emotion_classifier, 'selected_model', 'rule')}"
    )
    st.caption(f"当前情绪后端：{backend_name}")

workspace_tab, conclusion_tab, analysis_tab, model_tab, guide_tab = st.tabs(
    ["圆桌工作台", "讨论结论", "高级分析", "模型与实验", "使用说明"]
)

with workspace_tab:
    st.markdown(
        """
<div class="section-intro">
  <div class="section-intro-title">发起一场圆桌讨论</div>
  <div class="section-intro-text">选择案例或输入自定义议题，系统会先读取资料，再组织不同 Persona 的虚拟参与者进行多轮讨论。</div>
</div>
""",
        unsafe_allow_html=True,
    )
    cases = load_cases()
    case_labels = ["自定义议题"] + [f"{item['case_id']}｜{item['topic']}" for item in cases]
    selected_case = st.selectbox("快速案例", case_labels, label_visibility="collapsed")
    selected_data = None
    if selected_case != "自定义议题":
        selected_id = selected_case.split("｜", 1)[0]
        selected_data = next((item for item in cases if item["case_id"] == selected_id), None)

    topic_default = selected_data["topic"] if selected_data else "大学生是否应该广泛使用AI辅助学习？"
    default_source = (
        selected_data["source_text"] if selected_data else
        "近年来，生成式人工智能工具在高校学习场景中被广泛使用。它可以帮助学生检索资料、梳理思路和修改表达，但也可能带来过度依赖、学术诚信和评价公平等问题。"
    )
    topic = st.text_input("讨论议题", value=topic_default)
    source_mode = st.radio("资料来源", ["直接输入", "上传文件", "网页 URL"], horizontal=True)
    if source_mode == "上传文件":
        uploaded = st.file_uploader("上传 PDF / DOCX / TXT / MD / CSV", type=["pdf", "docx", "txt", "md", "csv"])
        if uploaded is not None:
            try:
                st.session_state["source_text"] = extract_from_upload(uploaded.name, uploaded.getvalue())
                st.success("资料导入成功。")
            except Exception as exc:
                st.error(f"导入失败：{exc}")
    elif source_mode == "网页 URL":
        url_col, button_col = st.columns([5, 1])
        with url_col:
            url = st.text_input("URL", label_visibility="collapsed", placeholder="https://example.com/article")
        with button_col:
            if st.button("抓取网页", use_container_width=True):
                try:
                    st.session_state["source_text"] = extract_from_url(url)
                    st.success("网页抓取成功。")
                except Exception as exc:
                    st.error(f"抓取失败：{exc}")
    if selected_data:
        st.session_state["source_text"] = default_source
    source_text = st.text_area(
        "议题资料",
        value=st.session_state.get("source_text", default_source),
        height=170,
        placeholder="粘贴与议题相关的背景资料、报道摘要或政策文本。",
    )

    action_col, hint_col = st.columns([1, 3])
    with action_col:
        run_clicked = st.button("开始圆桌讨论", type="primary", use_container_width=True)
    with hint_col:
        st.caption("系统将生成多轮发言，并同步完成情绪识别、论证抽取与最终结论归纳。")
    if run_clicked:
        try:
            source_text = trim_source_text(source_text)
            agents = load_agents(agent_file, use_llm=use_llm, provider=provider, model=model, limit=agent_num)
            manager = DebateManager(agents, rounds=rounds, emotion_classifier=emotion_classifier)
            with st.spinner("正在组织圆桌、生成发言并归纳结论..."):
                debate_result = manager.run(topic, source_text)
                update_session_result(manager, debate_result, agent_num, rounds, use_llm, provider, model)
            st.success("圆桌讨论完成。")
        except Exception as exc:
            st.error(f"运行失败：{exc}")

    result = st.session_state.get("debate_result")
    if result:
        st.divider()
        overview_a, overview_b, overview_c, overview_d = st.columns(4)
        overview_a.metric("参与者", len(result.get("agents", [])))
        overview_b.metric("发言数", len(result.get("speeches", [])))
        completed_rounds = max(
            (speech.get("round", 0) for speech in result.get("speeches", []) if isinstance(speech.get("round"), int)),
            default=0,
        )
        overview_c.metric("讨论轮数", completed_rounds)
        overview_d.metric("资料情绪", result.get("source_emotion", {}).get("label_zh", "未知"))

        render_conclusion_card(st.session_state.get("conclusion", {}))
        with st.expander("查看资料摘要与关键词"):
            st.write(result.get("summary", ""))
            render_pills(result.get("keywords", []))

        st.markdown("### 圆桌现场")
        speeches = result.get("speeches", [])
        numeric_rounds = sorted({
            speech["round"] for speech in speeches if isinstance(speech.get("round"), int)
        })
        round_options = ["全部对话"] + [f"第 {round_id} 轮" for round_id in numeric_rounds]
        if any(not isinstance(speech.get("round"), int) for speech in speeches):
            round_options.append("追问回应")
        selected_round = st.radio(
            "切换对话轮次",
            round_options,
            horizontal=True,
            label_visibility="collapsed",
            key="roundtable_round_filter",
        )
        render_roundtable(result, selected_round)
        with st.expander("查看发言生成与相似度技术信息"):
            technical_rows = [
                {
                    "轮次": speech_round_label(speech),
                    "Agent": speech.get("agent"),
                    "阶段": STAGE_ZH.get(speech.get("stage", ""), speech.get("stage", "")),
                    "生成来源": speech.get("generation_source", "unknown"),
                    "历史最高相似度": speech.get("max_previous_similarity", 0),
                    "情绪": speech.get("emotion", {}).get("label_zh", ""),
                    "情绪置信度": speech.get("emotion", {}).get("confidence", ""),
                }
                for speech in filter_speeches_by_round(speeches, selected_round)
            ]
            st.dataframe(pd.DataFrame(technical_rows), use_container_width=True, hide_index=True)

        st.markdown(
            """
<div class="followup-card">
  <div class="followup-title">继续追问</div>
  <div class="followup-text">向全部参与者或某一位 Agent 追加问题，系统会把新回应并入圆桌记录并重新归纳结论。</div>
</div>
""",
            unsafe_allow_html=True,
        )
        target_options = ["ALL"] + [agent["agent_id"] for agent in result.get("agents", [])]
        with st.form("follow_up_form", clear_on_submit=True, border=False):
            target_col, question_col, submit_col = st.columns(
                [1.25, 5.2, 1.25],
                gap="large",
                vertical_alignment="bottom",
            )
            with target_col:
                follow_target = st.selectbox("回应者", target_options, key="follow_target")
            with question_col:
                follow_question = st.text_input(
                    "追问内容",
                    placeholder="例如：如果必须制定规则，你建议采用什么边界？",
                )
            with submit_col:
                follow_clicked = st.form_submit_button("提交追问", use_container_width=True)
        if follow_clicked and follow_question.strip():
            manager = st.session_state.get("debate_manager")
            if manager is None:
                st.warning("当前会话没有可追问的圆桌，请重新运行。")
            else:
                with st.spinner("参与者正在回应，并重新归纳最终结论..."):
                    manager.follow_up(follow_question.strip(), target_agent_id=follow_target)
                    update_session_result(
                        manager,
                        result,
                        len(result.get("agents", [])),
                        manager.rounds,
                        use_llm,
                        provider,
                        model,
                    )
                st.rerun()

with conclusion_tab:
    conclusion = st.session_state.get("conclusion")
    report = st.session_state.get("report")
    if not conclusion:
        st.info("请先在“圆桌工作台”运行一次讨论。")
    else:
        st.markdown("### 决策摘要")
        render_conclusion_card(conclusion)
        analysis = st.session_state.get("analysis", {})
        left, right = st.columns(2)
        with left:
            st.markdown("#### 已识别共识")
            for item in analysis.get("consensus", []) or ["未检测到高置信度共识。"]:
                st.write(f"- {item}")
        with right:
            st.markdown("#### 核心分歧")
            for item in analysis.get("conflicts", []) or ["未检测到高置信度分歧。"]:
                st.write(f"- {item}")
        with st.expander("查看完整结构化 Markdown 报告"):
            st.markdown(report)
        st.download_button(
            "下载 Markdown 报告",
            data=report.encode("utf-8"),
            file_name=Path(st.session_state.get("report_path", "report.md")).name,
            type="primary",
        )

with analysis_tab:
    result = st.session_state.get("debate_result")
    analysis = st.session_state.get("analysis")
    scores = st.session_state.get("scores")
    verification = st.session_state.get("verification")
    if not analysis:
        st.info("运行讨论后，这里会展示 NLP 中间结果与可视化。")
    else:
        st.markdown("### NLP 高级分析")
        st.caption("以下内容用于课程实验、误差分析和模型解释，默认与客户端主体验分离。")
        with st.expander("Agent Persona 与六维 latent states"):
            for agent in result.get("agents", []):
                st.markdown(f"#### {agent['role_name']} · {agent['user_id']}")
                render_state_block(agent.get("latent_states", {}))
        with st.expander("论点、论据与反驳抽取"):
            st.dataframe(pd.DataFrame(analysis.get("arguments", [])), use_container_width=True, hide_index=True)
        with st.expander("交锋关系、共识与分歧"):
            st.markdown(f"**共同关注：** {'、'.join(analysis.get('shared_focus', [])) or '未检测到'}")
            st.dataframe(pd.DataFrame(analysis.get("clashes", [])), use_container_width=True, hide_index=True)
        with st.expander("情绪分布与逐轮轨迹"):
            render_emotion_distribution(analysis)
            render_emotion_trajectories(result.get("emotion_trajectories", {}))
        with st.expander("Agent 语义相似度"):
            render_similarity_heatmap(result.get("speeches", []))
        with st.expander("Debatrix 式多维评分"):
            render_scores(scores)
        with st.expander("系统终态检查"):
            st.metric("检查通过率", f"{verification['passed']}/{verification['total']}", f"{verification['score'] * 100:.1f}%")
            for item in verification["checks"]:
                st.write(f"{'通过' if item['passed'] else '未通过'} · {item['item']}")

with model_tab:
    st.markdown("### 模型与实验")
    st.caption("系统默认使用本机 Intel XPU 运行 MacBERT-large；不需要 Slurm 或计算服务器。轻量模型仅在主模型尚未训练时回退。")
    with st.expander("轻量情绪分类模型对比", expanded=True):
        metrics_path = BASE_DIR / "models" / "emotion_classifier" / "metrics.json"
        if metrics_path.exists():
            metrics = read_json(metrics_path)
            rows = [
                {
                    "模型": name,
                    "Accuracy": values.get("accuracy"),
                    "Macro-Precision": values.get("macro_precision"),
                    "Macro-Recall": values.get("macro_recall"),
                    "Macro-F1": values.get("macro_f1"),
                    "Weighted-F1": values.get("weighted_f1"),
                }
                for name, values in metrics.get("models", {}).items()
            ]
            model_df = pd.DataFrame(rows)
            st.dataframe(model_df, use_container_width=True, hide_index=True)
            if px is not None and not model_df.empty:
                st.plotly_chart(px.bar(model_df, x="模型", y=["Accuracy", "Macro-F1"], barmode="group"), use_container_width=True)
        else:
            st.info("尚未发现轻量模型训练结果。")
    with st.expander("Transformer 情绪模型"):
        transformer_metrics = BASE_DIR / transformer_dir / "metrics.json"
        if transformer_metrics.exists():
            st.json(read_json(transformer_metrics), expanded=False)
        else:
            st.code(
                ".\\train\\setup_xpu_env.ps1\n"
                ".\\train\\run_xpu_pipeline.ps1",
                language="powershell",
            )
            st.caption("完成训练后，在侧栏高级设置中将情绪识别后端切换为 Transformer。")
        transformer_error = st.session_state.get("transformer_load_error")
        if transformer_error:
            with st.expander("查看当前加载错误"):
                st.code(transformer_error)
    with st.expander("Emotion 模块消融实验"):
        exp_path = BASE_DIR / "outputs" / "experiments" / "emotion_ablation.json"
        if exp_path.exists():
            exp = read_json(exp_path)
            rows = []
            for name, item in exp.items():
                generation = item.get("generation_metrics", {})
                rows.append({
                    "设置": name,
                    "平均分": item.get("avg_overall"),
                    "情绪多样性": item.get("emotion_diversity"),
                    "情绪一致性": item.get("avg_emotion_consistency"),
                    "发言去重率": generation.get("unique_speech_ratio"),
                    "平均新信息比例": generation.get("mean_new_information_ratio"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("尚未生成 emotion ablation 结果。")
    with st.expander("Persona / History / Latent States 消融实验"):
        exp_path = BASE_DIR / "outputs" / "experiments" / "system_ablation.json"
        if exp_path.exists():
            exp = read_json(exp_path)
            rows = []
            for name, item in exp.items():
                generation = item.get("generation_metrics", {})
                rows.append({
                    "设置": name,
                    "平均分": item.get("avg_overall"),
                    "发言去重率": generation.get("unique_speech_ratio"),
                    "Distinct Token Ratio": generation.get("distinct_token_ratio"),
                    "平均新信息比例": generation.get("mean_new_information_ratio"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("尚未生成 system ablation 结果。")

with guide_tab:
    st.markdown("### 使用方式")
    st.markdown(
        """
1. 在侧栏选择参与者数量、讨论轮数；API 增强为可选功能。
2. 在“圆桌工作台”输入议题与资料，或选择内置案例。
3. 点击“开始圆桌讨论”，查看发言实录和总结性结论。
4. 在“讨论结论”下载完整 Markdown 报告。
5. 在“高级分析”和“模型与实验”查看 NLP 中间结果与实验数据。
"""
    )
    st.markdown("#### Python venv 环境与基础运行")
    st.code(
        """
py -3.11 -m venv nlp_finalProject
.\\nlp_finalProject\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train/train_emotion_classifier.py --output-dir models/emotion_classifier
streamlit run app.py
""".strip(),
        language="powershell",
    )
    st.markdown("#### Intel XPU 主模型训练")
    st.code(
        """
.\\train\\setup_xpu_env.ps1
.\\train\\run_xpu_pipeline.ps1
""".strip(),
        language="powershell",
    )
