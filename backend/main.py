import asyncio
import logging
import os
import tempfile
import time
import uuid

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
LOG_PATH = os.path.join(PROJECT_DIR, "server.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH)],
)

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader

import agents
import storage
import transcribe

app = FastAPI(title="oHR")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

THRESHOLD = 8  # below this: trigger the quick-interview follow-up, AND (if still below after it) show "under review"

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")


def decision_for(score) -> dict:
    if score is None:
        return {"decision": "pending", "decision_message": ""}
    if score >= THRESHOLD:
        return {
            "decision": "approved",
            "decision_message": "Great! Thank you an HR will soon get in touch with next steps",
        }
    return {
        "decision": "under_review",
        "decision_message": "Thank you for submission, your resume is under review",
    }


def extract_text(filename: str, raw: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            reader = PdfReader(tmp_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        finally:
            os.unlink(tmp_path)
    return raw.decode("utf-8", errors="ignore")


@app.post("/api/reconcile")
async def reconcile(job_title: str = Form(...), resume: UploadFile = File(...)):
    """Stage 1: specialists + the reconciliation loop. Split out as its own call
    (rather than folded into one big /api/analyze) so the UI gets a real
    checkpoint here before scoring runs, instead of one long opaque wait."""
    request_start = time.monotonic()
    raw = await resume.read()
    resume_text = extract_text(resume.filename, raw)
    if not resume_text.strip():
        return JSONResponse({"error": "Could not extract text from resume."}, status_code=400)

    try:
        specialists = await agents.run_specialists(job_title, resume_text)
        final_flags, reconciliation_history = await agents.run_reconciliation_loop(job_title, resume_text, specialists)
    except agents.AgentJSONError as e:
        return JSONResponse({"error": f"Analysis failed, please retry: {e}"}, status_code=502)

    positives = agents.flatten_specialist_positives(specialists)
    logging.getLogger("ohr").info(f"[/api/reconcile] total {time.monotonic() - request_start:.1f}s")

    session_id = str(uuid.uuid4())
    session = {
        "session_id": session_id,
        "job_title": job_title,
        "resume_text": resume_text,
        "specialists": specialists,
        "reconciliation_history": reconciliation_history,
        "final_flags": final_flags,
        "positives": positives,
        "first_pass": None,
        "final": None,
    }
    storage.save_session(session_id, session)

    return {
        "session_id": session_id,
        "job_title": job_title,
        "resume_text": resume_text,
        "specialists": specialists,
        "reconciliation_history": reconciliation_history,
        "flags": final_flags,
        "positives": positives,
    }


@app.post("/api/score")
async def score(request: Request):
    """Stage 2: score the already-reconciled flags AND generate the mandatory
    "Interview with oHR" questions, in parallel — the interview always happens
    now, regardless of score, so question generation isn't gated on anything."""
    request_start = time.monotonic()
    form = await request.form()
    session_id = form.get("session_id")
    if not session_id or not storage.session_exists(session_id):
        return JSONResponse({"error": "unknown session"}, status_code=404)

    session = storage.load_session(session_id)
    try:
        scoring, interview_questions = await asyncio.gather(
            agents.run_arbitrator_scoring(session["job_title"], session["resume_text"], session["final_flags"]),
            agents.run_interview_questions(session["job_title"], session["resume_text"], session["final_flags"]),
        )
    except agents.AgentJSONError as e:
        return JSONResponse({"error": f"Scoring failed, please retry: {e}"}, status_code=502)
    logging.getLogger("ohr").info(f"[/api/score] total {time.monotonic() - request_start:.1f}s")

    overall_score = scoring.get("overall_score")
    questions = [q.get("question", "") for q in interview_questions]

    first_pass = {
        "overall_score": overall_score,
        "summary": scoring.get("summary"),
        "reconciled_flags": session["final_flags"],
        "questions": questions,
    }
    session["first_pass"] = first_pass
    storage.save_session(session_id, session)

    return {
        "session_id": session_id,
        "overall_score": overall_score,
        "summary": first_pass["summary"],
        "questions": questions,
        "threshold": THRESHOLD,
    }


@app.post("/api/answer")
async def answer(request: Request):
    form = await request.form()
    session_id = form.get("session_id")
    if not session_id or not storage.session_exists(session_id):
        return JSONResponse({"error": "unknown session"}, status_code=404)

    session = storage.load_session(session_id)
    questions = session["first_pass"].get("questions", [])

    qa_pairs = []
    for i, question in enumerate(questions):
        audio_field = form.get(f"answer_audio_{i}")
        if audio_field is not None and hasattr(audio_field, "read"):
            raw = await audio_field.read()
            suffix = os.path.splitext(audio_field.filename or "audio.webm")[1] or ".webm"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                answer_text = transcribe.transcribe_audio(tmp_path)
            finally:
                os.unlink(tmp_path)
        else:
            answer_text = form.get(f"answer_text_{i}", "")
        qa_pairs.append({"question": question, "answer": answer_text})

    try:
        second_pass = await agents.run_arbitrator_second_pass(session["job_title"], session["first_pass"], qa_pairs)
    except agents.AgentJSONError as e:
        return JSONResponse({"error": f"Re-scoring failed, please retry: {e}"}, status_code=502)
    session["qa_pairs"] = qa_pairs
    session["final"] = second_pass
    storage.save_session(session_id, session)

    result = {
        "session_id": session_id,
        "job_title": session["job_title"],
        "previous_score": session["first_pass"].get("overall_score"),
        "overall_score": second_pass.get("overall_score"),
        "summary": second_pass.get("summary"),
        "flags": second_pass.get("final_flags", []),
        "qa_pairs": qa_pairs,
    }
    result.update(decision_for(second_pass.get("overall_score")))
    return result


@app.get("/api/report/{session_id}")
async def get_report(session_id: str):
    if not storage.session_exists(session_id):
        return JSONResponse({"error": "unknown session"}, status_code=404)
    return storage.load_session(session_id)


@app.get("/api/report/{session_id}/export", response_class=HTMLResponse)
async def export_report(session_id: str):
    if not storage.session_exists(session_id):
        return HTMLResponse("<h1>Not found</h1>", status_code=404)
    s = storage.load_session(session_id)
    result = s.get("final") or s.get("first_pass") or {}
    flags = result.get("final_flags") or result.get("reconciled_flags") or []
    score = result.get("overall_score")

    def flag_html(f):
        return f"""<div class="flag {f.get('severity','low')}">
            <strong>[{f.get('area','')}] {f.get('claim','')}</strong>
            <p>{f.get('concern','')}</p>
            <small>confidence: {f.get('confidence','')} · {f.get('status') or f.get('resolution','')}</small>
            <p class="reasoning">{f.get('reasoning','')}</p>
        </div>"""

    flags_html = "\n".join(flag_html(f) for f in flags)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
    <title>oHR Report — {s['job_title']}</title>
    <style>
    body{{font-family:-apple-system,sans-serif;max-width:720px;margin:40px auto;padding:0 20px;color:#1a1a1a}}
    .score{{font-size:64px;font-weight:700}}
    .flag{{border-left:4px solid #ccc;padding:8px 16px;margin:12px 0;background:#f7f7f7;border-radius:4px}}
    .flag.high{{border-color:#d64545}} .flag.medium{{border-color:#e0a83e}} .flag.low{{border-color:#5b9bd5}}
    .reasoning{{color:#555;font-size:14px}}
    </style></head><body>
    <h1>oHR — Resume Consistency Report</h1>
    <p>Role: <strong>{s['job_title']}</strong></p>
    <div class="score">{score}/10</div>
    <p>{result.get('summary','')}</p>
    <h2>Flags</h2>
    {flags_html or '<p>No flags raised.</p>'}
    </body></html>"""
    return HTMLResponse(html)


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
