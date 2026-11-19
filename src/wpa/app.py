"""The assistant as one object: knowledge Q&A, thread digests, the tool-using agent, memory and metrics."""
from __future__ import annotations

import os
from pathlib import Path

from . import config
from .agent import Agent, AgentReply
from .embed import HashingEmbedder
from .index import Index, Retriever
from .llm import ResponseCache, make_llm
from .memory import LongTermMemory
from .monitoring import Metrics
from .qa import Answer, QAPipeline
from .threads import Digest, DigestPipeline
from .tools import ActionGate, AuditLog, ToolRegistry, Workspace

# Refuse without a model call only below this top-1 cosine (bge-small). A value calibrated on the dev
# questions refused answerable test questions, so this is a floor (results/retrieval.json, "threshold").
QA_MIN_SIM = float(os.environ.get("WPA_QA_MIN_SIM", "0.5"))


class Assistant:
    def __init__(self, index: Index, llm, workspace: Workspace | None = None, state_dir: Path | None = None,
                 min_sim: float = 0.0, k: int = 6, metrics: Metrics | None = None):
        self.index, self.llm = index, llm
        self.metrics = metrics or Metrics()
        self.retriever = Retriever(index)
        self.qa = QAPipeline(self.retriever, llm, k=k, min_sim=min_sim)
        self.digester = DigestPipeline(llm)
        self.workspace = workspace or Workspace.demo()
        self.clock = self.workspace.clock
        db = (lambda name: str(state_dir / name)) if state_dir else (lambda name: ":memory:")
        self.audit = AuditLog(db("audit.sqlite"), self.clock)
        self.registry = ToolRegistry(self.workspace)
        self.gate = ActionGate(self.registry, self.audit)
        self.long = LongTermMemory(db("memory.sqlite"), self.clock)
        self.agent = Agent(llm, self.gate, self.long)

    @classmethod
    def from_config(cls, model: str | None = None, backend: str | None = None, corpus: str | None = None,
                    cache: bool = True) -> "Assistant":
        corpus = corpus or config.CORPUS
        if corpus == "demo" or not (config.INDEX / "meta.json").exists():
            from .demo import load_demo
            index, min_sim = Index.from_messages(load_demo(), HashingEmbedder()), 0.0
        else:
            index, min_sim = Index.load(config.INDEX), QA_MIN_SIM
        rc = ResponseCache(config.STATE / "llm_cache.sqlite") if cache else None
        return cls(index, make_llm(backend, model, rc), state_dir=config.STATE, min_sim=min_sim)

    def _record(self, op: str, calls) -> None:
        for c in calls:
            self.metrics.record(op, c)

    def ask(self, question: str, user_id: str = "anonymous") -> Answer:
        ans = self.qa.ask(question)
        self._record("qa", ans.calls)
        self.audit.append("qa", user_id, None, None, {"status": ans.status, "citations": ans.citations})
        return ans

    def digest(self, thread: str) -> Digest:
        msgs = self.index.thread_messages(thread)
        if not msgs:
            raise KeyError(thread)
        d = self.digester.run(thread, msgs)
        self._record("digest", d.calls)
        return d

    def chat(self, user_id: str, session_id: str, message: str) -> AgentReply:
        reply = self.agent.chat(user_id, session_id, message)
        self._record("agent", reply.calls)
        return reply

    def decide(self, user_id: str, action_id: str, approve: bool) -> AgentReply:
        return self.agent.resume(user_id, action_id, approve)
