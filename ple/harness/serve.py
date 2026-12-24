"""WebSocket server for one PLE task per connection (serve protocol version 1).

Our own implementation of the wire format in the kit's docs/protocol.md:
`TaskLink` sends requests and matches replies; `harness.solve` does the work.
"""

import asyncio
import base64
import contextlib
import itertools
import json
import os
import sys
import time
import traceback

import websockets

import harness

FRAME_LIMIT = 16 * 2**20
WRITE_PART = 5_000_000  # under the evaluator's 10 MB per write
CANCEL_GRACE_SEC = 6  # the evaluator hangs up 10 s after `cancel`


class Cancelled(Exception):
    """The evaluator ended the task, or the socket closed."""


class RequestFailed(Exception):
    """The evaluator answered `ok: false`."""


class TaskLink:
    def __init__(self, ws, task):
        self.ws = ws
        self.instruction = task["instruction"]
        self.workdir = task.get("workdir") or "/app"
        limits = task.get("limits") or {}
        self.exec_cap = int(limits.get("exec_timeout_sec") or 600)
        budget = limits.get("agent_timeout_sec")
        self.deadline = time.monotonic() + (budget or 6 * 3600)
        self.mcp_servers = task.get("mcp_servers") or []
        self.cancelled = asyncio.Event()
        self._ids = itertools.count(1)
        self._pending = {}

    def seconds_left(self):
        return self.deadline - time.monotonic()

    async def pump(self):
        """Hands each reply to its waiting request until the task is over."""
        try:
            async for frame in self.ws:
                message = json.loads(frame)
                if message.get("type") == "cancel":
                    break
                waiter = self._pending.pop(message.get("id"), None)
                if waiter and not waiter.done():
                    waiter.set_result(message)
        except (websockets.ConnectionClosed, ValueError):
            pass
        self.cancelled.set()
        for waiter in self._pending.values():
            if not waiter.done():
                waiter.set_exception(Cancelled())
        self._pending.clear()

    async def tell(self, **message):
        """Sends a one-way message (log, usage, done, error)."""
        await self.ws.send(json.dumps(message))

    async def ask(self, **message):
        if self.cancelled.is_set():
            raise Cancelled()
        rid = str(next(self._ids))
        waiter = asyncio.get_running_loop().create_future()
        self._pending[rid] = waiter
        await self.ws.send(json.dumps({**message, "id": rid}))
        reply = await waiter
        if reply.get("ok") is False:
            raise RequestFailed(reply.get("error") or "request refused")
        return reply

    async def exec(self, command, timeout=120):
        timeout = max(1, min(int(timeout), self.exec_cap))
        # NUL bytes make a frame malformed, and 20 of those end the session
        return await self.ask(
            type="exec", command=command.replace("\0", ""), timeout_sec=timeout
        )

    async def write(self, path, data):
        for start in range(0, max(len(data), 1), WRITE_PART):
            await self.ask(
                type="write_file",
                path=path,
                content_b64=base64.b64encode(data[start : start + WRITE_PART]).decode(),
                append=start > 0,
            )

    async def http(self, url, body, headers, timeout=300):
        reply = await self.ask(
            type="http",
            method="POST",
            url=url,
            headers=headers,
            body_b64=base64.b64encode(json.dumps(body).encode()).decode(),
            timeout_sec=timeout,
        )
        text = base64.b64decode(reply.get("body_b64") or "").decode("utf-8", "replace")
        return reply["status"], reply.get("headers") or {}, text


async def session(ws):
    link = TaskLink(ws, json.loads(await ws.recv()))
    pump = asyncio.create_task(link.pump())
    state = harness.State()
    work = asyncio.create_task(harness.solve(link, state))
    stop = asyncio.create_task(link.cancelled.wait())
    try:
        await asyncio.wait({work, stop}, return_when=asyncio.FIRST_COMPLETED)
        if not work.done():
            work.cancel()
            await asyncio.wait({work}, timeout=CANCEL_GRACE_SEC)
        failure = None
        if work.done() and not work.cancelled():
            failure = work.exception()
        if failure and not isinstance(failure, Cancelled):
            traceback.print_exception(failure, file=sys.stderr)
        with contextlib.suppress(websockets.ConnectionClosed):
            if isinstance(failure, harness.ModelUnavailable) and not state.model_calls:
                # nothing was attempted: say so instead of reporting a finished task
                await link.tell(type="error", message=str(failure)[:2000])
            else:
                await link.tell(type="done", final_message=state.final_message(failure))
    finally:
        for task in (work, stop, pump):
            task.cancel()


async def main():
    port = int(os.environ["PORT"])
    async with websockets.serve(
        session, "0.0.0.0", port, max_size=FRAME_LIMIT, ping_interval=None
    ):
        print(f"listening on {port}", file=sys.stderr, flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
