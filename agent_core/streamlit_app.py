import os
import importlib.util
import streamlit as st
import requests
import time
from io import BytesIO
from pathlib import Path

# 与 streamlit_app.py 同目录的 agent_core.py 直接加载，避免在 agent_core/ 下启动时
# sys.path 首位为当前目录，导致 `import agent_core` 误绑定到 agent_core.py（非包）而报错。
_AGENT_CORE_PATH = Path(__file__).resolve().parent / "agent_core.py"
if not _AGENT_CORE_PATH.is_file():
    raise FileNotFoundError(f"未找到 Agent 核心文件: {_AGENT_CORE_PATH}")
_spec = importlib.util.spec_from_file_location("_streamlit_agent_core_impl", _AGENT_CORE_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"无法加载: {_AGENT_CORE_PATH}")
_agent_core_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_agent_core_mod)
run_agent_turn = _agent_core_mod.run_agent_turn

# ==================== 配置 ====================
class ServiceConfig:
    """对接 deploy 目录下的 Fun-ASR-Nano（ASR）与 Fun-CosyVoice3（TTS）服务。"""
    ASR_URL = os.environ.get(
        "ASR_URL", "http://localhost:8002/v1/audio/transcriptions"
    )
    TTS_URL = os.environ.get(
        "TTS_URL", "http://localhost:8003/v1/audio/speech"
    )
    # 若设置 AGENT_URL，则走 HTTP 远程 Agent；否则进程内 run_agent_turn（推荐）
    AGENT_URL = os.environ.get("AGENT_URL", "").strip()


# ==================== 页面配置 ====================
st.set_page_config(
    page_title="语音助手",
    page_icon="🎙️",
    layout="wide"
)

# 自定义 CSS - 简约高级莫兰迪色系主题
st.markdown("""
<style>
    /* 主背景 - 温暖的米白色调 */
    .stApp { 
        background: linear-gradient(180deg, #faf9f7 0%, #f5f3f0 100%);
    }
    
    /* 隐藏默认元素 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* 消息容器 */
    .message-wrapper {
        display: flex;
        margin: 16px 0;
        align-items: flex-end;
    }
    
    .message-wrapper.user { justify-content: flex-end; }
    .message-wrapper.assistant { justify-content: flex-start; }
    
    /* 头像 */
    .avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        flex-shrink: 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    
    /* 用户头像在右，消息在左 */
    .user-avatar { 
        background: linear-gradient(135deg, #8b9dc3, #7589b8);
        margin-left: 12px;
        order: 2;
    }
    
    /* 机器人头像在左，消息在右 */
    .assistant-avatar { 
        background: linear-gradient(135deg, #d4a574, #c4956a);
        margin-right: 12px;
        order: 0;
    }
    
    /* 消息气泡 */
    .user-bubble {
        background: #ffffff;
        color: #2c2c2c;
        padding: 14px 18px;
        border-radius: 18px 18px 18px 4px;
        max-width: 65%;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        font-size: 15px;
        line-height: 1.6;
        border: 1px solid rgba(0,0,0,0.04);
        order: 1;
    }
    
    .assistant-bubble {
        background: #ffffff;
        color: #2c2c2c;
        padding: 14px 18px;
        border-radius: 18px 18px 4px 18px;
        max-width: 65%;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        font-size: 15px;
        line-height: 1.6;
        border: 1px solid rgba(0,0,0,0.04);
        order: 1;
    }
    
    /* 底部输入区 - 简约卡片式 */
    .input-container {
        position: fixed;
        bottom: 30px;
        left: 50%;
        transform: translateX(-50%);
        width: 92%;
        max-width: 680px;
        display: flex;
        gap: 12px;
        padding: 14px 18px;
        background: rgba(255,255,255,0.95);
        border-radius: 28px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        border: 1px solid rgba(0,0,0,0.06);
        backdrop-filter: blur(10px);
        align-items: center;
    }
    
    /* 按钮通用样式 - 简约扁平 */
    .action-btn {
        border: none;
        padding: 10px 20px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.25s ease;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        flex-shrink: 0;
    }
    
    .record-btn {
        background: #f0ebe6;
        color: #6b635a;
    }
    
    .record-btn:hover {
        background: #e8e2dc;
        transform: translateY(-1px);
    }
    
    .send-btn {
        background: #8b9dc3;
        color: white;
    }
    
    .send-btn:hover {
        background: #7589b8;
        transform: translateY(-1px);
    }
    
    /* 状态栏 - 极简 */
    .status-bar {
        position: fixed;
        bottom: 110px;
        left: 50%;
        transform: translateX(-50%);
        background: rgba(255,255,255,0.9);
        padding: 8px 18px;
        border-radius: 20px;
        color: #999;
        font-size: 12px;
        display: flex;
        gap: 12px;
        box-shadow: 0 2px 16px rgba(0,0,0,0.06);
        z-index: 100;
        border: 1px solid rgba(0,0,0,0.04);
        backdrop-filter: blur(10px);
    }
    
    .status-item { color: #8b9dc3; font-weight: 500; }
    
    /* 标题样式 - 优雅衬线 */
    .main-title {
        text-align: center;
        color: #3d3d3d;
        font-size: 26px;
        margin: 28px 0 8px;
        font-weight: 300;
        letter-spacing: 2px;
    }
    
    .subtitle {
        text-align: center;
        color: #999;
        font-size: 13px;
        margin-bottom: 24px;
        letter-spacing: 0.5px;
    }
    
    /* 延迟显示 */
    .latency-display {
        background: rgba(255,255,255,0.9);
        padding: 10px 20px;
        border-radius: 16px;
        color: #888;
        font-size: 12px;
        margin: 12px auto;
        max-width: 380px;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
        border: 1px solid rgba(0,0,0,0.04);
    }
    
    /* 录音状态指示 */
    .recording-indicator {
        color: #c9a87c;
        animation: pulse 1.5s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Streamlit 组件美化 */
    .stAudioInput > div {
        border: 1px solid rgba(0,0,0,0.08) !important;
        border-radius: 20px !important;
        background: #faf9f7 !important;
    }
    
    /* 侧边栏美化 */
    .css-1d391kg {
        background: #faf9f7;
    }
</style>
""", unsafe_allow_html=True)


# ==================== 初始化会话状态 ====================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_audio" not in st.session_state:
    st.session_state.current_audio = None

if "agent_recent_messages" not in st.session_state:
    st.session_state.agent_recent_messages = []

if "agent_history_summary" not in st.session_state:
    st.session_state.agent_history_summary = ""

if "agent_known_slots" not in st.session_state:
    st.session_state.agent_known_slots = {}


# ==================== API 函数 ====================
def transcribe_audio(audio_bytes: bytes, language: str = "zh") -> str:
    """Fun-ASR-Nano 语音转文字（OpenAI 兼容 /v1/audio/transcriptions）。"""
    try:
        # 检测音频格式
        if audio_bytes[:4] == b'RIFF':
            filename = "audio.wav"
            content_type = "audio/wav"
        elif audio_bytes[:8] == b'\x1aE\xdf\xa3':
            filename = "audio.webm"
            content_type = "audio/webm"
        else:
            filename = "audio.wav"
            content_type = "audio/wav"
        
        files = {"file": (filename, audio_bytes, content_type)}
        response = requests.post(ServiceConfig.ASR_URL, files=files, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            return result.get("text", "")
        else:
            st.error(f"Fun-ASR 错误: {response.status_code} - {response.text[:200]}")
    except Exception as e:
        st.error(f"Fun-ASR 错误: {e}")
    return ""


def call_agent(user_input: str) -> dict:
    """调用 Agent：默认进程内 run_agent_turn；设置 AGENT_URL 时走 HTTP。"""
    try:
        if ServiceConfig.AGENT_URL:
            response = requests.post(
                ServiceConfig.AGENT_URL,
                json={"query": user_input},
                timeout=120,
            )
            if response.status_code == 200:
                return response.json()
            return {
                "success": False,
                "error": f"HTTP {response.status_code}: {response.text[:200]}",
            }
        out = run_agent_turn(
            user_input,
            recent_messages=st.session_state.agent_recent_messages,
            history_summary=st.session_state.agent_history_summary,
            known_slots=st.session_state.agent_known_slots,
        )
        if out.get("success"):
            st.session_state.agent_recent_messages = out.get(
                "recent_messages", st.session_state.agent_recent_messages
            )
            st.session_state.agent_history_summary = out.get(
                "history_summary", st.session_state.agent_history_summary
            )
            if "known_slots" in out:
                st.session_state.agent_known_slots = out.get("known_slots") or {}
        return out
    except Exception as e:
        return {"success": False, "error": str(e), "final_answer": ""}


def text_to_speech(text: str, voice: str = "zf_xiaobei") -> bytes:
    """Fun-CosyVoice3 文字转语音（服务端兼容字段：voice/model 可被忽略）。"""
    try:
        response = requests.post(
            ServiceConfig.TTS_URL,
            json={
                "input": text,
                "voice": voice,
                "model": "cosyvoice3",
                "lang_code": "z",
            },
            timeout=60
        )
        if response.status_code == 200:
            return response.content
    except Exception as e:
        st.error(f"Fun-CosyVoice3 错误: {e}")
    return None


# ==================== 侧边栏设置 ====================
with st.sidebar:
    st.title("设置")
    
    st.markdown("### 语音设置（Fun-CosyVoice3）")
    voice_options = {
        "xiaobei (温柔女声)": "zf_xiaobei",
        "xiaoni (可爱女声)": "zf_xiaoni", 
        "xiaoxiao (甜美女声)": "zf_xiaoxiao",
        "xiaoyi (知性女声)": "zf_xiaoyi",
        "yunjian (阳光男声)": "zm_yunjian",
        "yunxi (磁性男声)": "zm_yunxi",
        "yunxia (活泼男声)": "zm_yunxia",
        "yunyang (成熟男声)": "zm_yunyang",
    }
    selected_voice = st.selectbox("选择音色", list(voice_options.keys()), index=0)
    current_voice = voice_options[selected_voice]
    st.caption("当前 TTS 为 Fun-CosyVoice3；上表为历史兼容字段，朗读风格主要由服务端 instruct 控制。")
    
    st.markdown("### 服务状态")
    st.markdown("- **Fun-ASR-Nano（ASR）**: ✅")
    st.markdown("- **vLLM（LLM）**: ✅")
    st.markdown("- **Fun-CosyVoice3（TTS）**: ✅")
    
    if st.button("清空对话"):
        st.session_state.messages = []
        st.session_state.agent_recent_messages = []
        st.session_state.agent_history_summary = ""
        st.session_state.agent_known_slots = {}
        st.rerun()

    st.markdown("### 文本测试（不经过 Fun-ASR）")
    text_probe = st.text_input("输入一句话", key="text_probe_input", placeholder="例如：上海明天天气怎么样？")
    if st.button("发送文本", key="text_probe_send"):
        if text_probe.strip():
            with st.spinner("🤖 处理中..."):
                agent_result = call_agent(text_probe.strip())
            if agent_result.get("success"):
                response_text = agent_result.get("final_answer", "抱歉，我没有理解。")
                tts_audio = text_to_speech(response_text, current_voice)
                st.session_state.messages.append(
                    {"role": "user", "text": text_probe.strip(), "audio": None}
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "text": response_text,
                        "audio": BytesIO(tts_audio) if tts_audio else None,
                    }
                )
                path = agent_result.get("path", "")
                st.caption(f"门控: {agent_result.get('gating', {}).get('label')} | 路径: {path}")
                st.rerun()
            else:
                st.error(agent_result.get("error", "未知错误"))


# ==================== 标题 ====================
st.markdown('<p class="main-title">🎙️ 语音助手</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Fun-ASR-Nano 识别 · vLLM 推理 · Fun-CosyVoice3 朗读 — 点击录音开始，录完后发送</p>',
    unsafe_allow_html=True,
)


# ==================== 聊天历史 ====================
audio_count = 0
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'''
        <div class="message-wrapper user">
            <div class="avatar user-avatar">🧑</div>
            <div class="user-bubble">{msg["text"]}</div>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="message-wrapper assistant">
            <div class="avatar assistant-avatar">🤖</div>
            <div class="assistant-bubble">{msg["text"]}</div>
        </div>
        ''', unsafe_allow_html=True)
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")
            audio_count += 1

# 自动播放最后一个音频
if audio_count > 0:
    st.markdown(f"""
    <script>
    setTimeout(() => {{
        const audioElements = window.parent.document.querySelectorAll('audio');
        if (audioElements.length > 0) {{
            const lastAudio = audioElements[audioElements.length - 1];
            lastAudio.play().catch(e => console.log('Autoplay blocked:', e));
        }}
    }}, 500);
    </script>
    """, unsafe_allow_html=True)


# ==================== 底部输入区 ====================
st.markdown('<div class="input-container">', unsafe_allow_html=True)

# 使用 session_state 保持音频状态
if "form_key" not in st.session_state:
    st.session_state.form_key = 0

# 录音按钮和发送按钮
col_left, col_mid, col_right = st.columns([2, 1, 1])

with col_left:
    # 使用 key 保持状态
    audio_data = st.audio_input(
        "",
        label_visibility="collapsed",
        key=f"audio_input_{st.session_state.form_key}"
    )
    # 更新 session_state 中的音频
    if audio_data:
        st.session_state.current_audio = audio_data

with col_mid:
    st.markdown("###")
    if st.button("🎤 录音", key="record_btn", use_container_width=True):
        st.rerun()

with col_right:
    st.markdown("###")
    if st.button("📤 发送", key="send_btn", use_container_width=True):
        # 使用 session_state 中保存的音频
        audio_to_send = st.session_state.get("current_audio")
        if audio_to_send:
            # 处理音频
            with st.spinner("🔄 Fun-ASR-Nano 识别中..."):
                asr_start = time.time()
                user_text = transcribe_audio(audio_to_send.getvalue())
                asr_time = int((time.time() - asr_start) * 1000)
            
            if user_text:
                with st.spinner("🤖 AI思考中..."):
                    agent_start = time.time()
                    agent_result = call_agent(user_text)
                    agent_time = int((time.time() - agent_start) * 1000)
                
                if agent_result.get("success"):
                    response_text = agent_result.get("final_answer", "抱歉，我没有理解。")
                    tts_audio = text_to_speech(response_text, current_voice)
                    
                    st.session_state.messages.append({
                        "role": "user",
                        "text": user_text,
                        "audio": None
                    })
                    st.session_state.messages.append({
                        "role": "assistant",
                        "text": response_text,
                        "audio": BytesIO(tts_audio) if tts_audio else None
                    })
                    
                    total_time = asr_time + agent_time
                    st.markdown(f'''
                    <div class="latency-display">
                        ⏱️ Fun-ASR: {asr_time}ms | Agent: {agent_time}ms | 总计: {total_time}ms
                    </div>
                    ''', unsafe_allow_html=True)
                    
                    # 更新 form_key 重建组件
                    st.session_state.form_key += 1
                    st.session_state.current_audio = None
                    st.rerun()
                else:
                    st.error(f"Agent错误: {agent_result.get('error')}")
            else:
                st.error("Fun-ASR 识别失败，请重试")
        else:
            st.warning("请先录音！")

st.markdown('</div>', unsafe_allow_html=True)


# ==================== 状态栏 ====================
st.markdown('''
<div class="status-bar">
    <span>🎙️ 语音助手</span>
    <span>|</span>
    <span class="status-item">vLLM</span>
    <span class="status-item">Fun-ASR-Nano</span>
    <span class="status-item">Fun-CosyVoice3</span>
</div>
''', unsafe_allow_html=True)
