"""The tool-using agent as a LangGraph state graph.

    start ──► model ──► run_tool ──► model ...          (read tools run at once; results go back to the model)
      │         ├─────► repair ────► model               (invalid JSON, unknown tool, invalid arguments)
      │         ├─────► propose ───► approve ──► finish  (write tools: a pending action, then interrupt())
      │         └─────► finish                           (final answer, model error, step limit)
      └───────────────► finish                           (memory commands: remember / forget / recall)

The model picks one action per step through a JSON protocol that every local model can follow (no native
tool-calling support needed). A write pauses the graph with LangGraph's ``interrupt()``; the checkpointer
keeps the paused run, and ``resume()`` continues it once the user confirms or rejects. The conversation of
a session is the graph state of thread ``"<user>::<session>"``. Policy (validation, ownership, expiry,
run-once, audit) stays in ``ActionGate``; the graph only orchestrates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.types import Command, interrupt

from .llm import LLMResult, parse_json_reply
from .memory import LongTermMemory, MemoryCommands, conversation_window
from .prompts import AGENT_SCHEMA, AGENT_SYSTEM
from .tools.gate import ActionGate, PendingAction
from .tools.services import ToolError

MAX_RESULT_CHARS = 1500


class AgentState(TypedDict, total=False):
    user_id: str
    session_id: str
    message: str
    history: Annotated[list[BaseMessage], add_messages]   # persisted turns of the session
    last_active: str
    memory_notes: list[str]
    memory_ids: list[str]
    scratch: list[dict]          # this turn's model replies and tool results
    action: dict | None          # the last parsed model action
    tool_calls: list[dict]
    calls: list[dict]            # LLM call records of this turn
    step: int
    repairs: int
    pending_id: str | None
    history_written: bool
    status: str
    reply: str


@dataclass
class AgentReply:
    status: str                  # answered | needs_confirmation | executed | rejected | expired | failed | memory | error
    text: str
    pending: PendingAction | None = None
    tool_calls: list[dict] = field(default_factory=list)
    calls: list[LLMResult] = field(default_factory=list)
    memory_ids: list[str] = field(default_factory=list)
    repairs: int = 0

    def public(self) -> dict:
        return {"status": self.status, "text": self.text,
                "pending_action": self.pending.public() if self.pending else None,
                "tool_calls": self.tool_calls, "memory_used": self.memory_ids}


def _record(result: LLMResult) -> dict:
    return {"text": result.text, "model": result.model, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens, "latency_ms": result.latency_ms,
            "cached": result.cached, "error": result.error}


class Agent:
    def __init__(self, llm, gate: ActionGate, long_term: LongTermMemory, max_steps: int = 4, max_repairs: int = 2,
                 max_tokens: int = 400, history_budget_tokens: int = 1200, idle_minutes: int = 30,
                 checkpointer=None):
        self.llm, self.gate, self.long = llm, gate, long_term
        self.commands = MemoryCommands(long_term)
        self.max_steps, self.max_repairs, self.max_tokens = max_steps, max_repairs, max_tokens
        self.history_budget, self.idle = history_budget_tokens, timedelta(minutes=idle_minutes)
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    @property
    def registry(self):
        return self.gate.registry

    @property
    def clock(self):
        return self.registry.workspace.clock

    @staticmethod
    def thread(user_id: str, session_id: str) -> dict:
        return {"configurable": {"thread_id": f"{user_id}::{session_id}"}}

    # ------------------------------------------------------------------------------------------- nodes
    def _start(self, s: AgentState) -> dict:
        now = self.clock.now()
        out: dict = {"scratch": [], "action": None, "tool_calls": [], "calls": [], "step": 0, "repairs": 0,
                     "pending_id": None, "history_written": False, "status": "", "reply": "",
                     "memory_notes": [], "memory_ids": []}
        last = s.get("last_active")
        if last and now - datetime.fromisoformat(last) > self.idle and s.get("history"):
            out["history"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]       # idle session: start afresh
        cmd = self.commands.handle(s["user_id"], s["message"])
        if cmd is not None:
            out.update(status="memory", reply=cmd.text)
            return out
        notes = self.long.search(s["user_id"], s["message"])
        out.update(memory_notes=[n.text for n in notes], memory_ids=[n.id for n in notes])
        return out

    def system_prompt(self, s: AgentState, note: str) -> str:
        user = self.registry.workspace.directory.users.get(s["user_id"], {"name": s["user_id"]})
        memory = "\n".join(f"- {t}" for t in s.get("memory_notes") or []) or "(none)"
        text = AGENT_SYSTEM.format(user_name=user["name"], user_id=s["user_id"], now=self.clock.now().isoformat(),
                                   memory=memory, tools=self.registry.prompt())
        return text + ("\n" + note if note else "")

    def prompt_messages(self, s: AgentState) -> list[dict]:
        kept, note = conversation_window(list(s.get("history") or []), self.history_budget)
        roles = {"human": "user", "ai": "assistant"}
        history = [{"role": roles.get(m.type, "user"), "content": str(m.content)} for m in kept]
        return [{"role": "system", "content": self.system_prompt(s, note)}, *history,
                {"role": "user", "content": s["message"]}, *(s.get("scratch") or [])]

    def _model(self, s: AgentState) -> dict:
        result = self.llm.chat(self.prompt_messages(s), schema=AGENT_SCHEMA, max_tokens=self.max_tokens)
        out: dict = {"calls": [*s.get("calls", []), _record(result)], "step": s.get("step", 0) + 1}
        if not result.ok:
            out["action"] = {"kind": "error", "error": result.error}
            return out
        obj = parse_json_reply(result.text)
        kind = obj.get("action") if obj else None
        if kind == "final_answer" and str(obj.get("answer", "")).strip():
            out["action"] = {"kind": "final", "answer": str(obj["answer"]).strip(), "raw": result.text}
        elif kind == "call_tool":
            tool, args = str(obj.get("tool", "")), obj.get("arguments", {})
            call = {"tool": tool, "arguments": args, "ok": False, "error": None, "write": False, "coerced": [],
                    "valid_as_sent": False}
            out["tool_calls"] = [*s.get("tool_calls", []), call]
            try:
                spec = self.registry.get(tool)
                call["write"] = spec.write
                if not isinstance(args, dict):
                    raise ToolError("arguments must be a JSON object")
                call["valid_as_sent"] = not self.registry.schema_errors(tool, args)
                args, call["coerced"] = self.registry.coerce(tool, args)
                call["arguments"] = args
                out["action"] = {"kind": "write" if spec.write else "read", "tool": tool, "arguments": args,
                                 "raw": result.text}
            except ToolError as exc:
                call["error"] = str(exc)
                out["action"] = {"kind": "invalid", "feedback": f"TOOL_ERROR {tool}: {exc}", "raw": result.text}
        else:
            out["action"] = {"kind": "invalid", "raw": result.text,
                             "feedback": 'TOOL_ERROR reply with one JSON object: {"action": "call_tool", ...} '
                                         'or {"action": "final_answer", "answer": "..."}'}
        return out

    def _route_model(self, s: AgentState) -> str:
        kind = s["action"]["kind"]
        if kind in ("error", "final"):
            return "finish"
        if kind == "invalid":
            return "repair" if s.get("repairs", 0) < self.max_repairs else "finish"
        if s.get("step", 0) > self.max_steps + self.max_repairs:
            return "finish"
        return "run_tool" if kind == "read" else "propose"

    def _repair(self, s: AgentState) -> dict:
        a = s["action"]
        return {"repairs": s.get("repairs", 0) + 1,
                "scratch": [*s.get("scratch", []), {"role": "assistant", "content": a.get("raw", "")},
                            {"role": "user", "content": a["feedback"]}]}

    def _tool_failed(self, s: AgentState, exc: Exception) -> dict:
        a = s["action"]
        calls = [dict(c) for c in s.get("tool_calls", [])]
        calls[-1]["error"] = str(exc)
        return {"tool_calls": calls, "repairs": s.get("repairs", 0) + 1,
                "action": {**a, "kind": "tool_error", "error": str(exc)},
                "scratch": [*s.get("scratch", []), {"role": "assistant", "content": a.get("raw", "")},
                            {"role": "user", "content": f"TOOL_ERROR {a['tool']}: {exc}"}]}

    def _run_tool(self, s: AgentState) -> dict:
        a = s["action"]
        try:
            out = self.gate.read(s["user_id"], a["tool"], a["arguments"])
        except ToolError as exc:
            return self._tool_failed(s, exc)
        calls = [dict(c) for c in s.get("tool_calls", [])]
        calls[-1]["ok"] = True
        body = json.dumps(out, ensure_ascii=False)[:MAX_RESULT_CHARS]
        return {"tool_calls": calls, "scratch": [*s.get("scratch", []), {"role": "assistant", "content": a["raw"]},
                                                 {"role": "user", "content": f"TOOL_RESULT {a['tool']}\n{body}"}]}

    def _route_after_tool(self, s: AgentState) -> str:
        failed = s["action"].get("kind") == "tool_error"
        if failed and s.get("repairs", 0) > self.max_repairs:
            return "finish"
        return "model"

    def _propose(self, s: AgentState) -> dict:
        a = s["action"]
        try:
            pending = self.gate.propose(s["user_id"], a["tool"], a["arguments"], s.get("session_id"))
        except ToolError as exc:
            return self._tool_failed(s, exc)
        calls = [dict(c) for c in s.get("tool_calls", [])]
        calls[-1]["ok"] = True
        text = f"Please confirm: {pending.summary}. (action {pending.id})"
        return {"tool_calls": calls, "pending_id": pending.id, "status": "needs_confirmation", "reply": text,
                "history_written": True, "history": [HumanMessage(s["message"]), AIMessage(text)]}

    def _route_after_propose(self, s: AgentState) -> str:
        if s.get("pending_id"):
            return "approve"
        return self._route_after_tool(s)

    def _approve(self, s: AgentState) -> dict:
        # No side effects before interrupt(): LangGraph re-runs this node from the top on resume.
        decision = interrupt({"action_id": s["pending_id"], "summary": s.get("reply", "")})
        user, action_id = s["user_id"], s["pending_id"]
        if isinstance(decision, dict) and decision.get("approve") is True:
            action = self.gate.confirm(user, action_id)
        else:
            action = self.gate.reject(user, action_id)
        texts = {"executed": f"Done: {action.summary}.", "rejected": "Cancelled; nothing was changed.",
                 "expired": "That request expired before it was confirmed; nothing was changed.",
                 "failed": f"It could not be completed: {action.error}"}
        return {"status": action.status, "reply": texts.get(action.status, action.status)}

    def _finish(self, s: AgentState) -> dict:
        status, reply = s.get("status", ""), s.get("reply", "")
        a = s.get("action") or {}
        if not status:
            if a.get("kind") == "final":
                status, reply = "answered", a["answer"]
            elif a.get("kind") == "error":
                status, reply = "error", f"The model call failed: {a.get('error')}"
            elif a.get("kind") == "tool_error":
                status, reply = "error", f"I could not complete the request: {a.get('error')}"
            elif a.get("kind") == "invalid":
                status, reply = "error", "The model did not return a valid action."
            else:
                status, reply = "error", "Stopped after the step limit without an answer."
        new = [AIMessage(reply)] if s.get("history_written") else [HumanMessage(s["message"]), AIMessage(reply)]
        return {"status": status, "reply": reply, "history": new, "last_active": self.clock.now().isoformat()}

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        for name, fn in (("start", self._start), ("model", self._model), ("repair", self._repair),
                         ("run_tool", self._run_tool), ("propose", self._propose), ("approve", self._approve),
                         ("finish", self._finish)):
            g.add_node(name, fn)
        g.add_edge(START, "start")
        g.add_conditional_edges("start", lambda s: "finish" if s.get("status") == "memory" else "model",
                                ["model", "finish"])
        g.add_conditional_edges("model", self._route_model, ["finish", "repair", "run_tool", "propose"])
        g.add_edge("repair", "model")
        g.add_conditional_edges("run_tool", self._route_after_tool, ["model", "finish"])
        g.add_conditional_edges("propose", self._route_after_propose, ["approve", "model", "finish"])
        g.add_edge("approve", "finish")
        g.add_edge("finish", END)
        return g

    # ------------------------------------------------------------------------------------------- API
    def _reply(self, out: dict) -> AgentReply:
        calls = [LLMResult(**{k: c[k] for k in ("text", "model", "prompt_tokens", "completion_tokens",
                                                "latency_ms", "cached", "error")}) for c in out.get("calls", [])]
        pending = self.gate.actions.get(out["pending_id"]) if out.get("pending_id") else None
        status = "needs_confirmation" if "__interrupt__" in out else out.get("status", "error")
        return AgentReply(status, out.get("reply", ""), pending, out.get("tool_calls", []), calls,
                          out.get("memory_ids", []), out.get("repairs", 0))

    def waiting_action(self, user_id: str, session_id: str) -> str | None:
        snap = self.graph.get_state(self.thread(user_id, session_id))
        return snap.values.get("pending_id") if "approve" in (snap.next or ()) else None

    def chat(self, user_id: str, session_id: str, message: str) -> AgentReply:
        waiting = self.waiting_action(user_id, session_id)
        if waiting:
            # A new message while a write waits for confirmation supersedes that write.
            self.gate.reject(user_id, waiting, event="superseded")
        out = self.graph.invoke({"user_id": user_id, "session_id": session_id, "message": message},
                                self.thread(user_id, session_id))
        return self._reply(out)

    def resume(self, user_id: str, action_id: str, approve: bool) -> AgentReply:
        """Confirm or reject a pending write. Only the user who asked for it can; it runs at most once."""
        action = self.gate._owned(user_id, action_id)
        if action.session_id is not None and self.waiting_action(user_id, action.session_id) == action_id:
            out = self.graph.invoke(Command(resume={"approve": approve}), self.thread(user_id, action.session_id))
            return self._reply(out)
        # The paused run is gone (superseded, or the service restarted): apply the decision directly.
        action = self.gate.confirm(user_id, action_id) if approve else self.gate.reject(user_id, action_id)
        return AgentReply(action.status, action.summary, action)

    def history(self, user_id: str, session_id: str) -> list[dict]:
        snap = self.graph.get_state(self.thread(user_id, session_id))
        return [{"role": m.type, "content": str(m.content)} for m in snap.values.get("history", [])]
