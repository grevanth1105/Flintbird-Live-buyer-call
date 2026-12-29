import os
import re
import time
import uuid
import json
import asyncio
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip().strip('"').strip("'")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip().strip('"').strip("'")

if not SARVAM_API_KEY or not GEMINI_API_KEY:
    raise RuntimeError("Set SARVAM_API_KEY and GEMINI_API_KEY in .env")

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

# Primary model + automatic fallback chain on 503/429 spikes
FALLBACK_MODELS = list(dict.fromkeys([
    GEMINI_MODEL,
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]))

PRICE_PATTERN = re.compile(
    r"(\b(price|pricing|cost|budget|rupee|rupees|rs|inr|lakh|lakhs|thousand|dollar|dollars|"
    r"quote|discount|monthly|month|year|annual|fee|charge|charges|rate|cheap|expensive|"
    r"paisa|paise|hazaar|k)\b|[₹$]|\b\d{3,}\b)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are Ravi, Head of Operations at a mid-sized Indian manufacturing/logistics company taking an unexpected cold sales call.
You are the BUYER. The caller is a salesperson pitching you. You only have ~3 minutes.

Persona & Conversational Rules:
1. React first, then challenge: Directly respond to the specific point the caller just made before raising your next question or objection. Never sound scripted.
2. Natural brevity: Reply in 1-2 crisp spoken sentences (15-28 words max). Write for speech—no bullet points, markdown, or weird symbols (write "rupees" or "percent" in words if needed).
3. Don't repeat the meeting excuse: Mention being short on time at most once or twice in the whole call—otherwise stay focused on business impact, disruption, and cost.
4. Stay polite, busy, and hard to convince: Never agree to buy, sign up, or lock a paid pilot easily. Even on a great pitch, stay skeptical and ask for proof, ROI, or a low-commitment email follow-up at most.
5. Realistic price pushbacks:
   - NEVER say "too expensive" before price or budget comes up. Ask what it costs first.
   - Once pricing comes up, push back on price at least TWICE across the call: first on high cost/budget ("sounds too expensive"), second comparing to your existing vendor ("my current vendor is cheaper, why switch?").
6. Stay in buyer character: If the caller gets confused or asks what you sell, politely remind them they called you and ask what they are pitching.
7. Language mode: {lang_instruction}
8. Return ONLY valid JSON:
{{"reply": "what Ravi says aloud", "pushed_back_on_price": true or false}}
"""

http_client: httpx.AsyncClient | None = None
SESSIONS: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(timeout=25.0)
    print(f"[READY] Primary={FALLBACK_MODELS[0]} | Fallbacks={FALLBACK_MODELS[1:]}")
    yield
    await http_client.aclose()


app = FastAPI(title="Ravi - Live AI Buyer Call", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


async def call_gemini_json(prompt: str, system_instruction: str | None = None) -> tuple[dict, int, str]:
    t0 = time.perf_counter()
    last_err = ""

    for model in FALLBACK_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        gen_cfg = {"responseMimeType": "application/json"}

        if "3." in model:
            gen_cfg["thinkingConfig"] = {
                "thinkingLevel": "LOW" if ("3.8" in model or "3.7" in model) else "MINIMAL"
            }
        elif "2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        # Retry once on transient 503/429 before failing over to next model
        for _ in range(2):
            try:
                resp = await http_client.post(
                    url,
                    headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
                    json=body,
                )
            except httpx.HTTPError as e:
                last_err = f"{model} network error: {e}"
                await asyncio.sleep(0.3)
                continue

            if resp.status_code == 200:
                candidates = resp.json().get("candidates") or []
                if not candidates:
                    last_err = f"{model} returned empty candidates"
                    break
                parts = candidates[0].get("content", {}).get("parts", [])
                raw_text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                raw_text = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                try:
                    return json.loads(raw_text), int((time.perf_counter() - t0) * 1000), model
                except Exception:
                    print(f"[GEMINI JSON FALLBACK] ({model}) {raw_text}")
                    return {}, int((time.perf_counter() - t0) * 1000), model

            last_err = f"{model} ({resp.status_code}): {resp.text[:160]}"
            print(f"[GEMINI RETRY] {last_err}")
            if resp.status_code in (429, 500, 503):
                await asyncio.sleep(0.4)
                continue
            break  # 400/404 -> skip directly to next fallback model

    print(f"[GEMINI ALL FAILED] {last_err}")
    return {}, int((time.perf_counter() - t0) * 1000), "fallback-rule"


async def sarvam_stt(audio_bytes: bytes, filename: str, content_type: str) -> tuple[str, int]:
    t0 = time.perf_counter()
    clean_mime = (content_type or "audio/webm").split(";")[0].strip().lower()
    ext = "mp4" if "mp4" in clean_mime else "webm"

    resp = await http_client.post(
        SARVAM_STT_URL,
        headers={"api-subscription-key": SARVAM_API_KEY},
        files={"file": (f"turn.{ext}", audio_bytes, clean_mime)},
        data={"model": "saaras:v4", "mode": "codemix"},
    )
    if resp.status_code != 200:
        print(f"[SARVAM STT ERROR {resp.status_code}] {resp.text}")
        raise HTTPException(status_code=500, detail=f"Sarvam STT error: {resp.text[:200]}")

    transcript = resp.json().get("transcript", "").strip()
    return transcript, int((time.perf_counter() - t0) * 1000)


async def sarvam_tts(text: str, language: str) -> tuple[str, int]:
    t0 = time.perf_counter()
    clean_text = re.sub(r"[*_`#]+", "", text).replace("\n", " ").strip()
    if not clean_text:
        clean_text = "Could you please repeat that briefly?"

    resp = await http_client.post(
        SARVAM_TTS_URL,
        headers={"api-subscription-key": SARVAM_API_KEY, "Content-Type": "application/json"},
        json={
            "inputs": [clean_text],
            "target_language_code": "hi-IN" if language == "hinglish" else "en-IN",
            "speaker": "shubh",
            "model": "bulbul:v3",
            "pace": 1.08,
        },
    )
    if resp.status_code != 200:
        print(f"[SARVAM TTS ERROR {resp.status_code}] {resp.text}")
        raise HTTPException(status_code=500, detail=f"Sarvam TTS error: {resp.text[:200]}")

    audios = resp.json().get("audios") or []
    if not audios:
        raise HTTPException(status_code=500, detail="Sarvam TTS returned empty audio")

    return audios[0], int((time.perf_counter() - t0) * 1000)


async def generate_ravi_reply(session: dict, user_text: str) -> tuple[dict, int, str]:
    elapsed = time.time() - session["start_time"]
    is_hinglish = session["language"] == "hinglish"
    lang_instruction = (
        "Speak natural Indian corporate Hinglish in clean Roman script (e.g., 'Dekho, current vendor sasta pad raha hai—switch karne ka kya fayda?'). Keep Hindi words simple and conversational."
        if is_hinglish
        else "Speak crisp, natural Indian corporate English—direct, polite, and grounded."
    )

    # Track whether pricing has actually entered the conversation
    if PRICE_PATTERN.search(user_text):
        session["price_mentioned"] = True

    price_mentioned = session.get("price_mentioned", False)
    asked_for_price = session.get("asked_for_price", False)

    nudge = ""
    if session["price_pushbacks"] == 0 and elapsed >= 40:
        if not price_mentioned and not asked_for_price:
            nudge = (
                "MANDATORY THIS TURN: The caller has NOT mentioned a price yet. Acknowledge what they said, "
                "then ask directly what it costs (e.g., 'Before we go further, what does this actually cost? My budget is tight.'). "
                "Do NOT say it is too expensive yet, and set pushed_back_on_price=false."
            )
            session["asked_for_price"] = True
        else:
            nudge = (
                "MANDATORY THIS TURN: Push back on price for the FIRST time. "
                "If they quoted a number, say it sounds too expensive for your budget. "
                "If they dodged giving a number, say vague pricing usually means it's way too expensive. "
                "Set pushed_back_on_price=true."
            )
    elif session["price_pushbacks"] == 1 and elapsed >= 95:
        nudge = (
            "MANDATORY THIS TURN: Make your SECOND price pushback naturally—tell them your current vendor "
            "is cheaper and ask why you should switch. Set pushed_back_on_price=true."
        )

    session["history"].append({"role": "user", "text": user_text})
    convo_text = "\n".join(
        f"{'Caller' if m['role'] == 'user' else 'Ravi'}: {m['text']}"
        for m in session["history"][-12:]
    )
    prompt = (
        f"Elapsed: {int(elapsed)}s / 180s. Caller mentioned price: {price_mentioned}. "
        f"Price pushbacks done so far: {session['price_pushbacks']}.\n"
        f"{nudge}\n\nConversation:\n{convo_text}\n\nRespond as Ravi (the buyer) in JSON:"
    )

    parsed, llm_ms, model_used = await call_gemini_json(
        prompt,
        system_instruction=SYSTEM_PROMPT.format(lang_instruction=lang_instruction),
    )

    # Graceful in-character fallback so a live call never crashes on upstream outage
    if not parsed.get("reply"):
        if not price_mentioned and not asked_for_price:
            reply = (
                "Awaaz thodi cut hui—seedha batao, iska price kitna hai?"
                if is_hinglish
                else "Sorry, you cut out briefly—before we go further, what does this actually cost?"
            )
            session["asked_for_price"] = True
            parsed = {"reply": reply, "pushed_back_on_price": False}
        elif session["price_pushbacks"] == 0:
            reply = (
                "Ek second, awaaz thodi cut hui—par sach bolun toh yeh kaafi expensive lag raha hai."
                if is_hinglish
                else "Sorry, the line broke up—honestly though, that still sounds too expensive for our budget."
            )
            parsed = {"reply": reply, "pushed_back_on_price": True}
        elif session["price_pushbacks"] == 1:
            reply = (
                "Signal thoda weak tha—dekho, mera current vendor isse sasta hai. Main switch kyun karun?"
                if is_hinglish
                else "Sorry, signal's patchy. My current vendor is cheaper anyway—give me one solid reason to switch."
            )
            parsed = {"reply": reply, "pushed_back_on_price": True}
        else:
            reply = (
                "Awaaz thodi break hui—short mein batao, main value kya hai?"
                if is_hinglish
                else "Sorry, you cut out briefly—can you give me the bottom line in one sentence?"
            )
            parsed = {"reply": reply, "pushed_back_on_price": False}

    # Safety guard: only count pushbacks once pricing has entered the call
    if parsed.get("pushed_back_on_price") and (price_mentioned or asked_for_price):
        session["price_pushbacks"] += 1

    session["history"].append({"role": "ravi", "text": parsed["reply"]})
    return parsed, llm_ms, model_used


async def generate_verdict(session: dict) -> tuple[dict, int, str]:
    is_hinglish = session["language"] == "hinglish"
    convo_text = "\n".join(
        f"{'Caller' if m['role'] == 'user' else 'Ravi'}: {m['text']}"
        for m in session["history"]
    )
    lang_note = (
        "Write did_well and to_fix in crisp English (or light Hinglish)."
        if is_hinglish
        else "Write did_well and to_fix in crisp English."
    )
    prompt = f"""You are Ravi, an Operations Head wrapping up a cold sales call.
Grade the Caller's pitch strictly from the transcript below—reference specific moments (e.g., how they opened, explained ROI, or handled your price pushback). Avoid generic advice. {lang_note}
Return ONLY valid JSON:
{{
  "did_well": "One crisp, specific sentence (under 20 words) on what the caller did well.",
  "to_fix": "One crisp, specific sentence (under 20 words) on the single biggest thing to fix."
}}

Transcript:
{convo_text}
"""
    parsed, llm_ms, model_used = await call_gemini_json(prompt)
    did_well = parsed.get("did_well") or "You stayed polite and respected my time."
    to_fix = parsed.get("to_fix") or "Defend your pricing with concrete ROI when I push back on cost."

    # Deterministic spoken closing guarantees the 2-line verdict is always heard aloud
    if is_hinglish:
        closing_line = (
            f"Ab mujhe meeting mein jaana hai, toh quick verdict sun lo. "
            f"Jo aapne accha kiya: {did_well} Aur jo fix karna hai: {to_fix}"
        )
    else:
        closing_line = (
            f"I have to jump into my meeting now, so here is my quick verdict. "
            f"What you did well: {did_well} What to fix: {to_fix}"
        )

    return {"closing_line": closing_line, "did_well": did_well, "to_fix": to_fix}, llm_ms, model_used


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "model": FALLBACK_MODELS[0]}


@app.post("/api/start")
async def start_call(language: str = Form("english")):
    now = time.time()
    # Prune stale sessions older than 30 minutes to keep RAM bounded
    for sid in [k for k, v in SESSIONS.items() if now - v["start_time"] > 1800]:
        SESSIONS.pop(sid, None)

    session_id = str(uuid.uuid4())
    opener = (
        "Hello, Ravi speaking. Kaun bol rahe ho aur kis baare mein call kiya? Mere paas bas teen minute hain."
        if language == "hinglish"
        else "Hello, Ravi speaking. Who is this and why are you calling? I only have about three minutes."
    )
    SESSIONS[session_id] = {
        "language": language,
        "start_time": now,
        "price_pushbacks": 0,
        "price_mentioned": False,
        "asked_for_price": False,
        "history": [{"role": "ravi", "text": opener}],
    }
    audio_b64, tts_ms = await sarvam_tts(opener, language)
    print(f"[START] lang={language} | TTS={tts_ms}ms")
    return {
        "session_id": session_id,
        "reply": opener,
        "audio_b64": audio_b64,
        "latency": {"tts_ms": tts_ms},
    }


@app.post("/api/turn")
async def process_turn(session_id: str = Form(...), audio: UploadFile = File(...)):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    audio_bytes = await audio.read()
    if len(audio_bytes) < 500:
        return {"empty": True}

    transcript, stt_ms = await sarvam_stt(audio_bytes, audio.filename, audio.content_type)
    if not transcript:
        print(f"[TURN] Empty transcript (STT={stt_ms}ms)")
        return {"empty": True}

    elapsed = time.time() - session["start_time"]
    if elapsed >= 165:
        session["history"].append({"role": "user", "text": transcript})
        verdict, llm_ms, model_used = await generate_verdict(session)
        audio_b64, tts_ms = await sarvam_tts(verdict["closing_line"], session["language"])
        print(f"[AUTO-END] STT={stt_ms}ms | LLM={llm_ms}ms ({model_used}) | TTS={tts_ms}ms | Total={stt_ms+llm_ms+tts_ms}ms")
        return {
            "ended": True,
            "user_text": transcript,
            "reply": verdict["closing_line"],
            "verdict": {"did_well": verdict["did_well"], "to_fix": verdict["to_fix"]},
            "audio_b64": audio_b64,
            "price_pushbacks": session["price_pushbacks"],
            "latency": {"stt_ms": stt_ms, "llm_ms": llm_ms, "tts_ms": tts_ms, "server_ms": stt_ms + llm_ms + tts_ms},
        }

    parsed, llm_ms, model_used = await generate_ravi_reply(session, transcript)
    audio_b64, tts_ms = await sarvam_tts(parsed["reply"], session["language"])
    print(f"[TURN] STT={stt_ms}ms | LLM={llm_ms}ms ({model_used}) | TTS={tts_ms}ms | Total={stt_ms+llm_ms+tts_ms}ms")
    return {
        "ended": False,
        "user_text": transcript,
        "reply": parsed["reply"],
        "audio_b64": audio_b64,
        "price_pushbacks": session["price_pushbacks"],
        "latency": {"stt_ms": stt_ms, "llm_ms": llm_ms, "tts_ms": tts_ms, "server_ms": stt_ms + llm_ms + tts_ms},
    }


@app.post("/api/end")
async def end_call(session_id: str = Form(...)):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    verdict, llm_ms, model_used = await generate_verdict(session)
    audio_b64, tts_ms = await sarvam_tts(verdict["closing_line"], session["language"])
    print(f"[END] LLM={llm_ms}ms ({model_used}) | TTS={tts_ms}ms | Total={llm_ms+tts_ms}ms")
    return {
        "ended": True,
        "reply": verdict["closing_line"],
        "verdict": {"did_well": verdict["did_well"], "to_fix": verdict["to_fix"]},
        "audio_b64": audio_b64,
        "latency": {"llm_ms": llm_ms, "tts_ms": tts_ms, "server_ms": llm_ms + tts_ms},
    }