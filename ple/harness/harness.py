"""The agent loop: survey, plan, compute in the task container, write, audit, finish.

What is deliberate here:
- A *ledger* (requirements, facts with sources, open items) is the agent's memory. It
  survives context compaction, so a small context window can still work for hours.
- Long tool output is saved inside the task container and only its head and tail enter
  the conversation; old outputs shrink to a pointer to that file.
- `finish` is a gate, not an exit: each named deliverable is opened and parsed in the
  container, then the model must re-check it against the instruction before it may end.
"""

import asyncio
import dataclasses
import json
import os
import random
import re
import shlex
import time

import httpx

SCRATCH = "/tmp/ledger"  # in the task container, outside every deliverable path


def env_int(name, default):
    return int(os.environ.get(name) or default)


MAX_TURNS = env_int("PLE_MAX_TURNS", 400)
AUDIT_ROUNDS = env_int("PLE_AUDIT_ROUNDS", 2)
MAX_TOKENS = env_int("PLE_MAX_TOKENS", 16000)
# longest silence allowed inside one streamed reply; a reply that keeps streaming is never cut,
# only bounded by max_tokens and the task's time left
CALL_TIMEOUT = env_int("PLE_CALL_TIMEOUT_SEC", 1500)
WRAP_UP_SEC = env_int("PLE_WRAP_UP_SEC", 900)
EARLY_SHARE = 0.3  # share of the time by which every deliverable should exist in a first version

# Working context per model, kept under each window so that quality and cost hold up.
CONTEXTS = (("gemini", 250_000), ("claude", 180_000), ("gemma", 120_000), ("gpt-oss", 100_000))

SYSTEM = """You are a senior engineer completing one project assignment alone, with tools that act \
inside the project's container (no internet). Nobody answers questions: decide, and state assumptions.

How to work:
1. Read the whole instruction. Record in the ledger every deliverable (exact path, format, units, \
required fields or sections) and every constraint.
2. Inspect the source files before computing. Open every file that could matter; for PDF use \
pdftotext/pymupdf, for xlsx openpyxl, for DXF ezdxf, for IFC ifcopenshell when they are installed. \
Record key values in the ledger with their source (file, sheet, page). When sources disagree, follow \
the governing one the documents name, and report the conflict.
3. Compute with scripts, never in your head. Carry units in variable names. Check magnitudes and test \
each limit against its code clause as quoted in the project files.
4. Write a first complete version of every deliverable early, then improve it.
5. Before finishing, re-open the deliverables and compare them with the ledger line by line.

Never invent source data. Modify only what the assignment asks for. Do not write scratch files next to \
deliverables; use /tmp/ledger. Call one or more tools in every reply until you call finish."""


def tool(name, description, required, /, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TEXT = {"type": "string"}
TOOLS = [
    tool(
        "bash",
        "Run a shell command in the task container. Each call is a fresh shell in the work directory. "
        "Use it to list, read and search files and to run Python.",
        ["command"],
        command=TEXT,
        timeout_sec={"type": "integer", "description": "default 120, at most 600"},
    ),
    tool(
        "write_file",
        "Create or overwrite a text file (scripts, reports, CSV, JSON).",
        ["path", "content"],
        path=TEXT,
        content=TEXT,
    ),
    tool(
        "ledger",
        "Replace your persistent notes: requirements and deliverables, facts with sources, decisions, "
        "open items. When old messages are summarised to save space, the latest version is kept.",
        ["notes"],
        notes=TEXT,
    ),
    tool(
        "finish",
        "Submit the work. Deliverables are checked first; you may get problems back to fix.",
        ["deliverables", "summary"],
        deliverables={"type": "array", "items": TEXT, "description": "absolute paths you produced"},
        summary={
            "type": "string",
            "description": "for the reviewer: results with units, basis, assumptions, conflicts, file paths",
        },
    ),
]
MCP_TOOLS = [
    tool(
        "apps_search",
        "Find tools of the project's applications (mail, documents, sheets, CAD ...) by keyword; "
        "returns names, descriptions and input schemas. An empty query lists all names.",
        ["query"],
        query=TEXT,
    ),
    tool(
        "apps_call",
        "Call one project application tool by the name apps_search returned.",
        ["name", "arguments"],
        name=TEXT,
        arguments={"type": "object"},
    ),
]

# Runs in the task container. Reports whether each path exists, is fresh and parses.
INSPECT = r'''
import csv, json, os, sys, zipfile
start = float(sys.argv[1])
def look(p):
    if not os.path.lexists(p): return "MISSING"
    if os.path.islink(p): return "PROBLEM: symbolic link, graders ignore it"
    if os.path.isdir(p):
        n = sum(len(f) for _, _, f in os.walk(p))
        return f"folder with {n} files" if n else "PROBLEM: empty folder"
    size, ext = os.path.getsize(p), os.path.splitext(p)[1].lower()
    if not size: return "PROBLEM: empty file"
    note = "" if os.path.getmtime(p) >= start else " (NOT changed since the task began)"
    try:
        if ext == ".json": json.load(open(p, encoding="utf-8"))
        elif ext == ".csv":
            rows = [r for r in csv.reader(open(p, encoding="utf-8-sig", newline="")) if r]
            widths = sorted({len(r) for r in rows})
            note += f", {len(rows)} rows, columns {widths}"
        elif ext == ".py": compile(open(p, encoding="utf-8").read(), p, "exec")
        elif ext in (".xlsx", ".docx", ".pptx", ".zip"):
            z = zipfile.ZipFile(p)
            if z.testzip(): return "PROBLEM: corrupt archive"
            if ext == ".zip": note += ", holds " + ", ".join(z.namelist()[:30])
        elif ext == ".pdf" and open(p, "rb").read(5) != b"%PDF-": return "PROBLEM: not a PDF"
    except Exception as e:
        return f"PROBLEM: does not parse as {ext}: {type(e).__name__}: {e}"
    return f"ok, {size} bytes{note}"
for p in sys.argv[2:]: print(p, "->", look(p))
'''

SURVEY = r"""
echo "== work directory"; pwd; ls -la
echo "== project files (size, path)"
find . /filesystem -xdev -type f -not -path '*/.git/*' -not -path '*/node_modules/*' -printf '%s %p\n' 2>/dev/null | head -300
echo "== tools"; for t in python3 pdftotext pdftoppm libreoffice soffice node; do command -v $t; done
python3 - <<'P' 2>/dev/null
import importlib.util as u
print("python modules:", *[m for m in "numpy scipy pandas openpyxl docx pptx fitz pypdf pdfplumber ezdxf ifcopenshell shapely matplotlib reportlab PIL cv2 yaml".split() if u.find_spec(m)])
P
"""


class ModelUnavailable(Exception):
    """The model gave no usable answer after every retry."""


class ContextOverflow(Exception):
    """The provider said the prompt is too long."""


@dataclasses.dataclass
class State:
    """What must survive if the task is cut off."""

    summary: str = ""
    ledger: str = ""
    model_calls: int = 0

    def final_message(self, failure=None):
        if self.summary:
            return self.summary
        reason = f" ({type(failure).__name__})" if failure else ""
        return (
            f"The work stopped before the final check{reason}. Files already written are the "
            "latest versions. Working notes:\n\n" + (self.ledger or "none")
        )


class Model:
    """Streaming Chat Completions client with retries; keeps provider-specific fields."""

    def __init__(self, link, state):
        self.link, self.state = link, state
        self.durations = []  # wall seconds of each successful model call
        self.name = os.environ["MODEL_NAME"]
        self.url = os.environ["MODEL_BASE_URL"].rstrip("/") + "/chat/completions"
        key = os.environ.get("MODEL_API_KEY") or "none"
        # the environment's proxy settings are honoured (the only route out)
        self.http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(30, read=CALL_TIMEOUT, write=120, pool=30),
        )
        self.context = env_int("PLE_CONTEXT_TOKENS", 0) or next(
            (size for word, size in CONTEXTS if word in self.name.lower()), 100_000
        )

    async def probe_context(self):
        """Fits the working context to a self-hosted server's window (llama.cpp's /props).

        A gateway without /props answers 404 and the defaults stay.
        """
        if os.environ.get("PLE_CONTEXT_TOKENS"):
            return
        root = self.url.rsplit("/chat/completions", 1)[0].removesuffix("/v1")
        try:
            reply = await self.http.get(root + "/props", timeout=20)
            window = int(reply.json()["default_generation_settings"]["n_ctx"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return
        if window > 4000:
            self.context = min(self.context, int(window * 0.85))

    def body(self, messages, tools):
        if "claude" in self.name.lower():  # Claude caches only where marked
            messages = list(messages)
            for i in {0, len(messages) - 1}:
                if isinstance(messages[i].get("content"), str) and messages[i]["content"]:
                    mark = {"type": "ephemeral"}
                    part = {"type": "text", "text": messages[i]["content"], "cache_control": mark}
                    messages[i] = {**messages[i], "content": [part]}
        body = {
            "model": self.name,
            "messages": messages,
            "max_tokens": min(MAX_TOKENS, self.context // 4),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
        if os.environ.get("PLE_REASONING_EFFORT"):
            body["reasoning_effort"] = os.environ["PLE_REASONING_EFFORT"]
        return body

    def call_seconds(self):
        """Typical wall time of one model call so far (upper median of the last 8)."""
        recent = sorted(self.durations[-8:])
        return recent[len(recent) // 2] if recent else 0.0

    async def chat(self, messages, tools=None):
        error = None
        for attempt in range(8):
            left = self.link.seconds_left() - 30
            if left <= 0:
                break
            if attempt:
                await asyncio.sleep(min(2**attempt + random.random(), 60, left))
            try:
                began = time.monotonic()
                async with asyncio.timeout(max(left, 1)):
                    reply = await self._stream(self.body(messages, tools))
                self.durations.append(time.monotonic() - began)
                return reply
            except httpx.HTTPStatusError as exc:
                text = exc.response.text[:600]
                code = exc.response.status_code
                error = f"HTTP {code}: {text}"
                if code in (400, 413) and re.search(r"context|too long|too many tokens|exceed", text, re.I):
                    raise ContextOverflow(text) from exc
                if code not in (408, 409, 425, 429) and code < 500:
                    break  # the same request would fail again
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            await self.link.tell(type="log", text=f"model call failed: {error}")
        raise ModelUnavailable(error or "no time left")

    async def _stream(self, body):
        text, calls, usage, ended = [], {}, {}, None
        async with self.http.stream("POST", self.url, json=body) as response:
            if response.status_code >= 400:
                await response.aread()
                response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(f"error in stream: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    ended = choice.get("finish_reason") or ended
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    for part in delta.get("tool_calls") or []:
                        self._merge(calls, part)
        if ended is None:
            raise ValueError("the stream ended without a finish reason")
        self.state.model_calls += 1
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        await self.link.tell(
            type="usage",
            model=self.name,
            input_tokens=usage.get("prompt_tokens") or 0,
            output_tokens=usage.get("completion_tokens") or 0,
            cache_read_tokens=cached,
        )
        message = {"role": "assistant", "content": "".join(text)}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return message, ended

    @staticmethod
    def _merge(calls, part):
        index = part.get("index") or 0
        call = calls.setdefault(
            index, {"id": f"call_{index}", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        function = part.get("function") or {}
        call["id"] = part.get("id") or call["id"]
        call["function"]["name"] += function.get("name") or ""
        call["function"]["arguments"] += function.get("arguments") or ""
        # e.g. Gemini's thought signatures, which must be sent back unchanged
        call.update({k: v for k, v in part.items() if k not in ("index", "id", "type", "function") and v})
        call["function"].update({k: v for k, v in function.items() if k not in ("name", "arguments") and v})


class Apps:
    """Minimal MCP client over the evaluator's http request."""

    def __init__(self, link):
        self.link, self.tools, self.sessions = link, {}, {}
        self.ids = 0

    async def rpc(self, server, method, params=None, notify=False):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.sessions.get(server["url"], {}),
        }
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            self.ids += 1
            body["id"] = self.ids
        status, reply_headers, text = await self.link.http(server["url"], body, headers)
        if status >= 400:
            raise ValueError(f"MCP HTTP {status}: {text[:500]}")
        session_id = {k.lower(): v for k, v in reply_headers.items()}.get("mcp-session-id")
        if session_id:
            self.sessions.setdefault(server["url"], {})["Mcp-Session-Id"] = session_id
        if notify:
            return None
        for reply in self.replies(text):
            if reply.get("id") == body["id"]:
                if reply.get("error"):
                    raise ValueError(f"MCP error: {reply['error']}")
                return reply.get("result") or {}
        raise ValueError("MCP server sent no reply")

    @staticmethod
    def replies(text):
        if text.lstrip().startswith(("{", "[")):
            chunks = [text]
        else:  # server-sent events: one event per blank-line block
            chunks = []
            for block in re.split(r"\r?\n\r?\n", text):
                data = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
                if data:
                    chunks.append("\n".join(data))
        for chunk in chunks:
            value = json.loads(chunk)
            yield from (value if isinstance(value, list) else [value])

    async def load(self):
        for server in self.link.mcp_servers:
            hello = await self.rpc(
                server,
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "ledger-harness", "version": "1"},
                },
            )
            version = hello.get("protocolVersion") or "2025-06-18"
            self.sessions.setdefault(server["url"], {})["MCP-Protocol-Version"] = version
            await self.rpc(server, "notifications/initialized", notify=True)
            cursor = None
            for _ in range(100):
                page = await self.rpc(server, "tools/list", {"cursor": cursor} if cursor else {})
                for item in page.get("tools") or []:
                    name = item["name"]
                    if name in self.tools:
                        name = f"{server.get('name')}.{name}"
                    self.tools[name] = (server, item)
                cursor = page.get("nextCursor")
                if not cursor:
                    break

    def search(self, query):
        words = re.findall(r"[a-z0-9]+", query.lower())
        if not words:
            return "\n".join(self.tools)
        scored = []
        for name, (_, item) in self.tools.items():
            description = (item.get("description") or "").lower()
            score = sum(3 * (w in name.lower()) + (w in description) for w in words)
            if score:
                scored.append((-score, name, item))
        scored.sort(key=lambda row: row[:2])
        return "\n\n".join(
            f"{name}: {(item.get('description') or '')[:600]}\ninput: {json.dumps(item.get('inputSchema'))[:2500]}"
            for _, name, item in scored[:8]
        ) or "no match; an empty query lists every name"

    async def call(self, name, arguments):
        if name not in self.tools:
            return f"no tool named {name!r}; use apps_search"
        server, item = self.tools[name]
        result = await self.rpc(server, "tools/call", {"name": item["name"], "arguments": arguments})
        parts = [
            block.get("text") if block.get("type") == "text" else f"[{block.get('type')} content not shown]"
            for block in result.get("content") or []
        ]
        body = "\n".join(p or "" for p in parts) or json.dumps(result.get("structuredContent") or {})
        return ("TOOL ERROR: " if result.get("isError") else "") + body


def deliverable_paths(instruction, workdir):
    """Absolute file paths the instruction asks to write (in backticks, under an output folder)."""
    found = []
    for path in re.findall(r"`(/[^`\s]+\.[A-Za-z0-9]{1,5})`", instruction):
        if re.search(r"/(output|outputs|submission|deliverables?)/", path) and path not in found:
            found.append(path)
    return found[:20]


def tokens(value):
    """A cautious estimate: engineering text is full of digits, about 3 characters per token."""
    return len(json.dumps(value, ensure_ascii=False)) // 3


class Agent:
    def __init__(self, link, state):
        self.link, self.state = link, state
        self.model = Model(link, state)
        self.apps = Apps(link)
        self.tools = TOOLS + (MCP_TOOLS if link.mcp_servers else [])
        self.output_chars = min(24_000, int(self.model.context * 0.25))
        self.saved = 0
        self.finishes = 0
        self.wrapping_up = False
        self.done = False
        self.task_start = 0
        self.head = []
        self.turns = []
        self.targets = []  # deliverable paths named in the instruction
        self.pushed = False
        self.budget = link.seconds_left()

    # ---- context -------------------------------------------------------------

    def messages(self):
        # Append-only: nothing after the newest message changes from turn to turn, so the
        # provider's prompt cache (or llama.cpp's KV cache) covers everything already sent.
        return self.head + self.turns

    async def status(self, turn):
        """One line appended to the turn's last tool result: time left and deliverables on disk."""
        left = self.link.seconds_left()
        line = f"[{int(left // 60)} minutes left"
        missing = []
        if self.targets:
            probe = "for p in " + " ".join(map(shlex.quote, self.targets)) + '; do [ -s "$p" ] || echo "$p"; done'
            try:
                missing = (await self.link.exec(probe, 30))["output"].split()
            except Exception as exc:  # `ok: false`: the status line is optional
                if type(exc).__name__ != "RequestFailed":
                    raise
            line += "; deliverables missing: " + (", ".join(missing) if missing else "none")
        line += "]"
        calls_left = left / max(self.model.call_seconds(), 1)
        if missing and not self.pushed and (left < self.budget * (1 - EARLY_SHARE) or calls_left < 15):
            self.pushed = True
            line += (
                "\nA deliverable still does not exist. Write a complete first version of every missing "
                "deliverable now, at its exact path, with your best current values; refine it afterwards."
            )
        return line

    async def fit(self, target=0.7):
        """Shrinks old tool output, then replaces old turns by a summary."""
        limit = int(self.model.context * target)
        for message in self.turns[:-8]:
            if tokens(self.messages()) <= limit:
                return
            for call in message.get("tool_calls") or []:  # superseded ledger copies
                if call["function"]["name"] == "ledger" and len(call["function"]["arguments"]) > 200:
                    call["function"]["arguments"] = json.dumps({"notes": "(superseded by a later version)"})
            content = message.get("content") or ""
            if message["role"] == "tool" and len(content) > 700:
                where = re.search(r"\[full output: \S+", content)
                pointer = f"\n{where.group(0)}" if where else ""
                message["content"] = content[:400] + f"\n[older output dropped]{pointer}"
        if tokens(self.messages()) > limit:
            await self.compact()

    async def compact(self):
        """Keeps the last turns that fit in a quarter of the context; summarises the rest."""
        cut, size = len(self.turns), 0
        while cut and size + tokens(self.turns[cut - 1]) < self.model.context * 0.25:
            cut -= 1
            size += tokens(self.turns[cut])
        # a tool result must follow the assistant message that asked for it
        while cut < len(self.turns) and self.turns[cut]["role"] == "tool":
            cut += 1
        old, self.turns = self.turns[:cut], self.turns[cut:]
        if not old:
            return
        transcript = "\n".join(
            f"{m['role']}: {(m.get('content') or '')[:1200]}"
            + "".join(f"\n  -> {c['function']['name']} {c['function']['arguments'][:600]}" for c in m.get("tool_calls") or [])
            for m in old
        )
        transcript = transcript[-int(self.model.context * 1.2) :]
        prompt = (
            "Summarise this work log for the engineer who continues it: findings with numbers, units and "
            "sources; files written and their state; what failed; what remains. No preamble.\n\n" + transcript
        )
        try:
            reply, _ = await self.model.chat([{"role": "user", "content": prompt}])
            summary = reply["content"]
        except (ModelUnavailable, ContextOverflow) as exc:
            summary = f"(summary unavailable: {exc}) The ledger and the files on disk are the record."
        ledger = self.state.ledger or "(empty)"
        self.turns.insert(
            0, {"role": "user", "content": f"[Summary of earlier work]\n{summary}\n\n[Your current ledger]\n{ledger}"}
        )
        await self.link.tell(type="log", text=f"compacted {len(old)} messages")

    # ---- tools ---------------------------------------------------------------

    async def clip(self, text):
        if len(text) <= self.output_chars:
            return text
        self.saved += 1
        path = f"{SCRATCH}/out{self.saved}.txt"
        await self.link.write(path, text.encode())
        half = self.output_chars // 2
        return (
            f"{text[:half]}\n\n[... {len(text) - 2 * half} characters cut ...]\n\n{text[-half:]}\n"
            f"[full output: {path} ; read parts of it with sed -n]"
        )

    async def run_tool(self, name, raw):
        try:
            args = json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as exc:
            return f"ERROR: the arguments are not valid JSON ({exc}). Send the call again."
        try:
            if name == "bash":
                reply = await self.link.exec(str(args["command"]), args.get("timeout_sec") or 120)
                note = " (timed out)" if reply.get("timed_out") else ""
                return await self.clip(f"exit code {reply['exit_code']}{note}\n{reply['output']}")
            if name == "write_file":
                data = str(args["content"]).encode()
                await self.link.write(str(args["path"]), data)
                return f"wrote {len(data)} bytes to {args['path']}"
            if name == "ledger":
                self.state.ledger = str(args["notes"])[: self.model.context // 2]
                return "ledger saved"
            if name == "apps_search" and self.link.mcp_servers:
                return await self.clip(self.apps.search(str(args.get("query") or "")))
            if name == "apps_call" and self.link.mcp_servers:
                return await self.clip(await self.apps.call(str(args["name"]), args.get("arguments") or {}))
            if name == "finish":
                return await self.finish(args)
            return f"ERROR: there is no tool named {name!r}"
        except KeyError as exc:
            return f"ERROR: missing argument {exc}"
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"
        except Exception as exc:  # `ok: false` from the evaluator; the task goes on
            if type(exc).__name__ != "RequestFailed":
                raise
            return f"ERROR: {exc}"

    async def finish(self, args):
        paths = args.get("deliverables") or []
        if isinstance(paths, str):
            paths = [paths]
        paths = [str(p) for p in paths]
        self.state.summary = str(args.get("summary") or "")
        self.finishes += 1
        command = f"python3 {SCRATCH}/inspect.py {self.task_start} " + " ".join(map(shlex.quote, paths))
        reply = await self.link.exec(command, 120)
        report = reply["output"].strip() if paths else "no deliverable named"
        broken = bool(re.search(r"-> (MISSING|PROBLEM)", report))
        rounds = AUDIT_ROUNDS + (2 if broken else 0)
        if self.wrapping_up or self.finishes > rounds:
            self.done = True
            return "accepted"
        return (
            f"NOT SUBMITTED YET. File check:\n{report}\n\nNow audit as a strict reviewer who did not do the "
            "work. Re-read the instruction above. For each requirement: open the deliverable, quote the value "
            "or section that answers it, and confirm the path, file format, field names, units, sign and "
            "rounding. Recompute the two or three results that matter most by an independent method, against "
            "the source files. Fix what is wrong, then call finish again with a corrected summary."
        )

    # ---- loop ----------------------------------------------------------------

    async def begin(self):
        await self.model.probe_context()
        self.output_chars = min(24_000, int(self.model.context * 0.25))
        await self.link.exec(f"mkdir -p {SCRATCH}")
        await self.link.write(f"{SCRATCH}/inspect.py", INSPECT.encode())
        clock = await self.link.exec("date +%s")
        found = re.search(r"\d{9,}", clock["output"])
        self.task_start = int(found.group(0)) if found else 0
        self.targets = deliverable_paths(self.link.instruction, self.link.workdir)
        survey = await self.link.exec(SURVEY, 120)
        apps = ""
        if self.link.mcp_servers:
            try:
                await self.apps.load()
                names = ", ".join(self.apps.tools)
                apps = f"\n\n== project applications: {len(self.apps.tools)} tools (apps_search, apps_call)\n{names[:4000]}"
            except Exception as exc:  # the files may still be enough to work with
                apps = f"\n\n== project applications could not be listed: {exc}"
        opening = (
            f"# Assignment\n\n{self.link.instruction}\n\n# Container survey\n\n"
            f"{await self.clip(survey['output'])}{apps}\n\n"
            "Start by writing the ledger: deliverables with exact paths and formats, constraints, and a short plan."
        )
        self.head = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": opening}]

    async def run(self):
        await self.begin()
        budget = self.link.seconds_left()
        wrap_up = min(WRAP_UP_SEC, budget * 0.25)
        idle = 0
        for turn in range(MAX_TURNS):
            left = self.link.seconds_left()
            if left < 45:
                break
            # a slow model gets the closing request early enough for several more calls
            closing = max(wrap_up, min(4 * self.model.call_seconds(), budget * 0.5))
            if not self.wrapping_up and (left < closing or turn >= MAX_TURNS - 12):
                self.wrapping_up = True
                self.turns.append(
                    {
                        "role": "user",
                        "content": "Time is nearly up. Make sure every deliverable exists at its exact path "
                        "with your best values now, then call finish.",
                    }
                )
            await self.fit()
            try:
                reply, ended = await self.model.chat(self.messages(), self.tools)
            except ContextOverflow:
                self.model.context = int(self.model.context * 0.7)
                if self.model.context < 6000:
                    raise ModelUnavailable("the assignment does not fit the model's context") from None
                await self.compact()
                continue
            calls = reply.get("tool_calls") or []
            for call in calls:  # ids must be unique over the conversation
                if call["id"].startswith("call_") and len(call["id"]) < 9:
                    call["id"] = f"call_{turn}_{call['id'][5:]}"
            if not calls:
                idle += 1
                if idle >= 4:
                    self.state.summary = self.state.summary or reply["content"]
                    break
                if reply["content"].strip():
                    self.turns.append(reply)
                hint = "Your reply was cut off; use smaller steps. " if ended == "length" else ""
                self.turns.append(
                    {"role": "user", "content": hint + "Use a tool to continue, or call finish if the work is complete."}
                )
                continue
            idle = 0
            self.turns.append(reply)
            for call in calls:
                function = call["function"]
                began = time.monotonic()
                result = await self.run_tool(function["name"], function["arguments"])
                await self.link.tell(
                    type="log",
                    # sizes only: task content must not be logged
                    text=f"[{turn}] {function['name']} ({len(function['arguments'])} chars) -> "
                    f"{len(result)} chars in {time.monotonic() - began:.1f}s",
                )
                if result.startswith("ERROR: the arguments are not valid JSON"):
                    function["arguments"] = "{}"  # some providers refuse a history with broken JSON
                self.turns.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if self.done:
                return
            self.turns[-1]["content"] += "\n\n" + await self.status(turn)


async def solve(link, state):
    agent = Agent(link, state)
    try:
        await agent.run()
    finally:
        await agent.model.http.aclose()
