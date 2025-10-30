# app/main.py
from __future__ import annotations

import math
from datetime import datetime, timedelta, time
from typing import List, Optional, Dict, Any, Literal, Tuple
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

# =============================================================================
# In-memory state (placeholder) — will be swapped with persistent storage later
# =============================================================================
_DB: Dict[str, Dict[str, Any]] = {
    # "student_id": {"profile": StudentProfileDict}
}

# =============================================================================
# Pydantic Schemas
# =============================================================================

LearningNeed = Literal["adhd", "dyslexia", "none"]

class ProductivityWindow(BaseModel):
    start: str = Field(..., description="HH:MM (24h) local time start")
    end: str = Field(..., description="HH:MM (24h) local time end")

    @field_validator("start", "end")
    @classmethod
    def _validate_hhmm(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%H:%M")
        except Exception:
            raise ValueError("Time must be in HH:MM (24h) format")
        return v

class StudyPreference(BaseModel):
    pomodoro_minutes: int = Field(25, ge=10, le=60)
    short_break_minutes: int = Field(5, ge=3, le=20)
    long_break_minutes: int = Field(15, ge=10, le=45)
    cycles_before_long_break: int = Field(4, ge=2, le=8)
    preferred_windows: List[ProductivityWindow] = Field(
        default_factory=lambda: [ProductivityWindow(start="09:00", end="12:00"),
                                 ProductivityWindow(start="19:00", end="21:00")]
    )

class StudentProfile(BaseModel):
    student_id: str
    name: str
    timezone: str = Field("UTC", description="IANA timezone, e.g., 'Asia/Kolkata'")
    learning_need: LearningNeed = "none"
    preferences: StudyPreference = Field(default_factory=StudyPreference)

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except Exception:
            raise ValueError("Invalid IANA timezone")
        return v

class CalendarEvent(BaseModel):
    title: str
    start_iso: str  # ISO 8601 with timezone
    end_iso: str

    @model_validator(mode="after")
    def _validate_order(self):
        s = datetime.fromisoformat(self.start_iso)
        e = datetime.fromisoformat(self.end_iso)
        if e <= s:
            raise ValueError("end_iso must be after start_iso")
        return self

class TaskItem(BaseModel):
    subject: str
    title: str
    due_date: Optional[str] = Field(None, description="YYYY-MM-DD")
    estimated_minutes: int = Field(..., ge=15, le=8*60)
    priority: int = Field(3, ge=1, le=5, description="1=highest urgency")
    kind: Literal["assignment", "exam", "reading", "review", "project"] = "assignment"

class DailyPlanRequest(BaseModel):
    student_id: str
    date: str = Field(..., description="YYYY-MM-DD in student's local timezone")
    tasks: List[TaskItem]
    existing_events: List[CalendarEvent] = Field(default_factory=list)
    day_start: str = Field("07:00", description="HH:MM local")
    day_end: str = Field("23:00", description="HH:MM local")

class ScheduledBlock(BaseModel):
    start_iso: str
    end_iso: str
    label: str
    subject: Optional[str] = None
    task_title: Optional[str] = None
    block_type: Literal["study", "break", "event"] = "study"
    technique: Optional[Literal["pomodoro", "timebox"]] = None
    notes: Optional[str] = None

class DailyPlanResponse(BaseModel):
    date: str
    timezone: str
    blocks: List[ScheduledBlock]
    summary: str

class QuizRequest(BaseModel):
    passage: str
    num_questions: int = Field(5, ge=1, le=20)

class MCQ(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str

class QuizResponse(BaseModel):
    items: List[MCQ]
    format: Literal["mcq_json"] = "mcq_json"

class SummaryRequest(BaseModel):
    content: str
    format: Literal["cornell", "outline"] = "cornell"

class CornellNote(BaseModel):
    cues: List[str]
    notes: List[str]
    summary: str

class OutlineNode(BaseModel):
    heading: str
    bullets: List[str]

class SummaryResponse(BaseModel):
    format: str
    cornell: Optional[CornellNote] = None
    outline: Optional[List[OutlineNode]] = None

class NudgeRequest(BaseModel):
    student_id: str
    situation: str  # e.g., "procrastination", "celebration", "overwhelm", "missed_session"
    detail: Optional[str] = None

class NudgeResponse(BaseModel):
    message: str
    tone: Literal["empathetic_coach"] = "empathetic_coach"

# =============================================================================
# Utility helpers
# =============================================================================

def _parse_hhmm_on_date(hhmm: str, d: datetime, tz: ZoneInfo) -> datetime:
    hh, mm = map(int, hhmm.split(":"))
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz)

def _overlap(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return not (a_end <= b_start or b_end <= a_start)

def _min_to_td(minutes: int) -> timedelta:
    return timedelta(minutes=minutes)

def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))

# =============================================================================
# Agents (minimal but functional baselines)
# =============================================================================

class AnalyticsAgent:
    """
    Maintains/uses student profile and simple heuristics to infer effective study patterns.
    In a later file, we'll plug in persistence + performance analytics + embeddings.
    """
    def get_profile(self, student_id: str) -> StudentProfile:
        if student_id not in _DB or "profile" not in _DB[student_id]:
            raise HTTPException(status_code=404, detail="Profile not found")
        return StudentProfile.model_validate(_DB[student_id]["profile"])

    def upsert_profile(self, profile: StudentProfile) -> None:
        _DB.setdefault(profile.student_id, {})
        _DB[profile.student_id]["profile"] = profile.model_dump()

    def effective_pomodoro_length(self, profile: StudentProfile) -> Tuple[int, int, int, int]:
        """
        Adjust Pomodoro lengths for ADHD/dyslexia needs.
        """
        p = profile.preferences
        if profile.learning_need == "adhd":
            # Smaller, more frequent breaks tend to help executive function
            return (
                _clamp(p.pomodoro_minutes - 5, 15, 30),
                _clamp(p.short_break_minutes + 2, 5, 15),
                p.long_break_minutes,
                p.cycles_before_long_break
            )
        if profile.learning_need == "dyslexia":
            # Slightly longer focus blocks but fewer cycles
            return (
                _clamp(p.pomodoro_minutes + 5, 20, 40),
                p.short_break_minutes,
                p.long_break_minutes,
                _clamp(p.cycles_before_long_break - 1, 2, 8)
            )
        return (p.pomodoro_minutes, p.short_break_minutes, p.long_break_minutes, p.cycles_before_long_break)

    def preferred_windows(self, profile: StudentProfile, date: datetime) -> List[Tuple[datetime, datetime]]:
        tz = ZoneInfo(profile.timezone)
        windows = []
        for w in profile.preferences.preferred_windows:
            s = _parse_hhmm_on_date(w.start, date, tz)
            e = _parse_hhmm_on_date(w.end, date, tz)
            if e > s:
                windows.append((s, e))
        return windows

class SchedulingAgent:
    """
    Converts tasks + constraints into a concrete time-block plan using Pomodoro/timeboxing.
    Later we’ll slot in Google Calendar integration and dynamic re-planning hooks.
    """
    def generate_daily_plan(
        self,
        profile: StudentProfile,
        req: DailyPlanRequest,
        analytics: AnalyticsAgent
    ) -> DailyPlanResponse:

        tz = ZoneInfo(profile.timezone)
        day = datetime.fromisoformat(req.date + "T00:00:00").replace(tzinfo=tz)
        day_start = _parse_hhmm_on_date(req.day_start, day, tz)
        day_end = _parse_hhmm_on_date(req.day_end, day, tz)

        # Busy intervals from existing events
        busy: List[Tuple[datetime, datetime, str]] = []
        for ev in req.existing_events:
            s = datetime.fromisoformat(ev.start_iso)
            e = datetime.fromisoformat(ev.end_iso)
            busy.append((s, e, ev.title))

        # Build free windows intersected with preferred productivity windows
        preferred = analytics.preferred_windows(profile, day)
        if not preferred:
            preferred = [(day_start, day_end)]
        else:
            # intersect preferred with [day_start, day_end]
            clipped = []
            for s, e in preferred:
                s2 = max(s, day_start)
                e2 = min(e, day_end)
                if e2 > s2:
                    clipped.append((s2, e2))
            preferred = clipped or [(day_start, day_end)]

        # Slice preferred windows by removing busy intervals
        free_slots: List[Tuple[datetime, datetime]] = []
        for ws, we in preferred:
            cursor = ws
            local_busy = [b for b in busy if _overlap(ws, we, b[0], b[1])]
            # sort by start
            local_busy.sort(key=lambda x: x[0])
            for bs, be, _ in local_busy:
                if bs > cursor:
                    free_slots.append((cursor, min(bs, we)))
                cursor = max(cursor, be)
                if cursor >= we:
                    break
            if cursor < we:
                free_slots.append((cursor, we))

        # Sort tasks by (priority asc, due_date asc, estimated_minutes desc)
        def due_key(t: TaskItem) -> datetime:
            if t.due_date:
                return datetime.fromisoformat(t.due_date + "T23:59:59").replace(tzinfo=tz)
            return day_end + timedelta(days=3650)
        tasks = sorted(req.tasks, key=lambda t: (t.priority, due_key(t), -t.estimated_minutes))

        focus_len, short_break, long_break, cycles_before_long = analytics.effective_pomodoro_length(profile)

        # Allocate using Pomodoro cycles, inserting breaks
        blocks: List[ScheduledBlock] = []
        cycles_done = 0
        slot_idx = 0

        def place_block(start: datetime, duration_min: int, label: str, subject: str, task_title: str) -> ScheduledBlock:
            end = start + _min_to_td(duration_min)
            return ScheduledBlock(
                start_iso=start.isoformat(),
                end_iso=end.isoformat(),
                label=label,
                subject=subject,
                task_title=task_title,
                block_type="study",
                technique="pomodoro",
            )

        while tasks and slot_idx < len(free_slots):
            slot_start, slot_end = free_slots[slot_idx]
            cursor = slot_start

            # If this slot is consumed, advance
            if cursor >= slot_end:
                slot_idx += 1
                continue

            # Pull next task
            task = tasks[0]
            remaining = task.estimated_minutes

            # Attempt to place as many pomodoros as fit in this slot
            placed_any = False
            while remaining > 0 and cursor + _min_to_td(focus_len) <= slot_end:
                # Place focus block
                label = f"{task.subject}: {task.title}"
                b = place_block(cursor, focus_len, label, task.subject, task.title)
                blocks.append(b)
                cursor += _min_to_td(focus_len)
                remaining -= focus_len
                placed_any = True

                # Insert a break if more time remains in slot & more work remains
                if remaining > 0 and cursor + _min_to_td(short_break) <= slot_end:
                    cycles_done += 1
                    break_len = long_break if (cycles_done % cycles_before_long == 0) else short_break
                    break_len = min(break_len, int((slot_end - cursor).total_seconds() // 60))
                    if break_len >= 3:
                        blocks.append(ScheduledBlock(
                            start_iso=cursor.isoformat(),
                            end_iso=(cursor + _min_to_td(break_len)).isoformat(),
                            label="Break",
                            block_type="break",
                            technique="pomodoro",
                            notes="Move, hydrate, quick reset"
                        ))
                        cursor += _min_to_td(break_len)

            # If some of the task remains but slot ended, move to next slot
            task.estimated_minutes = remaining

            # If task finished, pop and continue
            if task.estimated_minutes <= 0:
                tasks.pop(0)

            # Move to the next free slot if current exhausted
            if cursor >= slot_end:
                slot_idx += 1
            else:
                # Update current free slot head
                free_slots[slot_idx] = (cursor, slot_end)

            # If nothing was placed due to tiny slot, bump slot
            if not placed_any:
                slot_idx += 1

        # Add existing events as "event" blocks for visibility
        for s, e, title in busy:
            blocks.append(ScheduledBlock(
                start_iso=s.isoformat(), end_iso=e.isoformat(),
                label=title, block_type="event"
            ))

        # Sort final blocks chronologically
        blocks.sort(key=lambda b: b.start_iso)

        summary = f"Planned {sum(1 for b in blocks if b.block_type=='study')} study blocks and {sum(1 for b in blocks if b.block_type=='break')} breaks. "\
                  f"Timezone: {profile.timezone}."

        return DailyPlanResponse(
            date=req.date,
            timezone=profile.timezone,
            blocks=blocks,
            summary=summary
        )

class ContentAgent:
    """
    Generates study materials: quizzes, formatted summaries, and motivational nudges.
    This is the primary candidate for LoRA fine-tuning.
    The functions below are deterministic baselines (no external model calls).
    """
    def quiz_from_passage(self, passage: str, k: int) -> QuizResponse:
        # Super-lightweight baseline MCQ generator:
        #  - split into sentences
        #  - create cloze-style questions by blanking a key noun-ish token (heuristic)
        #  - generate distractors by simple edits/shuffles
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', passage) if len(s.strip()) > 20]
        items: List[MCQ] = []
        for i, s in enumerate(sentences[:k]):
            words = s.split()
            if len(words) < 6:
                continue
            # pick a middle token as the "answer"
            idx = max(1, min(len(words)-2, math.floor(len(words)/2)))
            answer = re.sub(r'[^\w\-]', '', words[idx])
            if not answer or answer.isdigit() or len(answer) < 3:
                continue
            stem = words.copy()
            stem[idx] = "_____"
            question = " ".join(stem)
            # very naive distractors
            distractors = []
            if len(answer) > 4:
                distractors.append(answer[::-1])  # reversed
                distractors.append(answer[:-1] + answer[-1].upper())
            distractors.append(answer.lower() if answer[0].isupper() else answer.capitalize())
            # ensure uniqueness
            opts = [answer] + [d for d in distractors if d and d.lower() != answer.lower()]
            # pad if needed
            while len(opts) < 4:
                opts.append(answer + str(len(opts)))
            # shuffle options deterministically by index
            order = [(j, o) for j, o in enumerate(opts[:4])]
            order = order[1:4] + order[:1]  # simple rotation to avoid always index 0
            options = [o for _, o in order]
            correct_index = options.index(answer) if answer in options else 0
            explanation = f"The blank was taken from the original sentence: '{s}'."
            items.append(MCQ(question=question, options=options, correct_index=correct_index, explanation=explanation))
        if not items:
            # fallback single question
            items = [MCQ(
                question="What is the main idea of the passage?",
                options=["Concept A", "Concept B", "Concept C", "Concept D"],
                correct_index=0,
                explanation="Baseline fallback when cloze generation fails."
            )]
        return QuizResponse(items=items)

    def summarize(self, content: str, fmt: Literal["cornell","outline"]) -> SummaryResponse:
        import textwrap
        # Heuristic splitter
        paras = [p.strip() for p in content.split("\n") if p.strip()]
        key_points = []
        for p in paras:
            # take first sentence as cue, rest as notes
            first_period = p.find(". ")
            if first_period == -1:
                key_points.append((p[:80], p))
            else:
                cue = p[:first_period+1]
                notes = p[first_period+1:]
                key_points.append((cue, notes))
        if fmt == "cornell":
            cues = [c for c, _ in key_points][:10]
            notes = [textwrap.shorten(n, width=200, placeholder="…") for _, n in key_points][:10]
            summary = textwrap.shorten(" ".join(paras), width=300, placeholder="…")
            return SummaryResponse(format="cornell", cornell=CornellNote(cues=cues, notes=notes, summary=summary))
        # outline
        outline: List[OutlineNode] = []
        for i, (c, n) in enumerate(key_points[:10], 1):
            bullets = [b.strip() for b in n.replace("•", "-").split("-") if b.strip()]
            if not bullets:
                bullets = [n]
            outline.append(OutlineNode(heading=f"{i}. {c}", bullets=bullets[:5]))
        return SummaryResponse(format="outline", outline=outline)

    def nudge(self, profile: StudentProfile, situation: str, detail: Optional[str]) -> NudgeResponse:
        # Persona: empathetic, specific, non-judgmental, action-oriented, tiny next step.
        prefix = f"Hey {profile.name}, "
        if situation == "procrastination":
            msg = (
                f"{prefix}no shame—starting is the hardest part. Let’s try just one tiny step: "
                f"set a 10-minute timer and open the first resource you need. "
                f"After that, take a short break and decide if you want to do one more 10. You’ve got this."
            )
        elif situation == "overwhelm":
            msg = (
                f"{prefix}it looks like there’s a lot on your plate. Let’s shrink it: pick the ONE task "
                f"that moves the needle most and do a single {profile.preferences.pomodoro_minutes}-minute focus block. "
                f"Everything else can wait until that timer ends."
            )
        elif situation == "missed_session":
            msg = (
                f"{prefix}missing a session happens. We’ll adjust the plan, not the goal. "
                f"Let’s schedule a catch-up block today in your next free 30 minutes."
            )
        else:  # celebration or default
            msg = (
                f"{prefix}nice work! Consistency compounds. Mark this as a streak day and give yourself "
                f"a small reward—then choose a micro-goal for tomorrow to keep momentum."
            )
        return NudgeResponse(message=msg)

class OrchestratorAgent:
    """
    High-level planner: decomposes goals and calls specialist agents.
    In this minimal prototype, orchestration is straightforward; later we will add
    multi-step planning and dynamic re-planning hooks.
    """
    def __init__(self, analytics: AnalyticsAgent, scheduling: SchedulingAgent, content: ContentAgent):
        self.analytics = analytics
        self.scheduling = scheduling
        self.content = content

    def generate_daily_plan(self, req: DailyPlanRequest) -> DailyPlanResponse:
        profile = self.analytics.get_profile(req.student_id)
        return self.scheduling.generate_daily_plan(profile, req, self.analytics)

    def quiz_from_passage(self, r: QuizRequest) -> QuizResponse:
        return self.content.quiz_from_passage(r.passage, r.num_questions)

    def summarize(self, r: SummaryRequest) -> SummaryResponse:
        return self.content.summarize(r.content, r.format)

    def nudge(self, r: NudgeRequest) -> NudgeResponse:
        profile = self.analytics.get_profile(r.student_id)
        return self.content.nudge(profile, r.situation, r.detail)

# =============================================================================
# FastAPI App + Routes
# =============================================================================

app = FastAPI(
    title="Agentic Study Planner (Prototype)",
    version="0.1.0",
    description="Multi-agent study planner API with adaptive scheduling, content generation, and coaching."
)

_analytics = AnalyticsAgent()
_scheduling = SchedulingAgent()
_content = ContentAgent()
_orchestrator = OrchestratorAgent(_analytics, _scheduling, _content)

@app.get("/health")
def health():
    return {"status": "ok"}

# --- Profile management -------------------------------------------------------

class UpsertProfileRequest(StudentProfile):
    pass

@app.post("/profile/upsert")
def upsert_profile(req: UpsertProfileRequest):
    _analytics.upsert_profile(StudentProfile.model_validate(req.model_dump()))
    return {"ok": True}

@app.get("/profile/{student_id}", response_model=StudentProfile)
def get_profile(student_id: str):
    return _analytics.get_profile(student_id)

# --- Planning ----------------------------------------------------------------

@app.post("/plan/daily", response_model=DailyPlanResponse)
def plan_daily(req: DailyPlanRequest):
    # Validate profile availability inside orchestrator
    return _orchestrator.generate_daily_plan(req)

# --- Content generation -------------------------------------------------------

@app.post("/content/quiz", response_model=QuizResponse)
def generate_quiz(req: QuizRequest):
    return _orchestrator.quiz_from_passage(req)

@app.post("/content/summary", response_model=SummaryResponse)
def generate_summary(req: SummaryRequest):
    return _orchestrator.summarize(req)

# --- Coaching -----------------------------------------------------------------

@app.post("/coach/nudge", response_model=NudgeResponse)
def coach_nudge(req: NudgeRequest):
    return _orchestrator.nudge(req)

# --- Run local (optional) -----------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
