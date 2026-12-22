"""How much time does the SDK add to a model call?

Compares the OpenAI client alone with the same client traced by Zoroval, against a fake provider and a
fake ingest endpoint on this machine. Every row runs in a process of its own.

    pip install -e . openai
    python benchmarks/call_overhead.py                  # one call at a time, then many at once
    python benchmarks/call_overhead.py --json out.json

- before: from the app's call to the moment the HTTP client is handed the request.
- after:  from the HTTP client's reply to the app having the result.
- threads and asyncio: whole-call time with many calls in flight, against a provider that answers in 50 ms.
- loop lag: how late a 1 ms asyncio timer fires while those calls run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "zv_ingest_abcdefghijkl_" + "x" * 30
SIZES = {"10 KB": 10_000, "100 KB": 100_000, "1 MB": 1_000_000}
BUSY_SIZES = ("100 KB", "1 MB")
MODES = ("bare", "off", "basic", "off+exporter", "basic+exporter")
TEXT = ("Order 48213 was delayed at the hub, so the customer asked for a refund of Rs 1,499 and wrote from "
        "priya@example.com on 12 March. The agent checked the courier page, found no scan since Tuesday, "
        "and offered a replacement or the money back within five days. ")
REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
         "choices": [{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": TEXT * 8}}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}


def messages(size: int) -> list[dict]:
    body = (TEXT * 9)[:2000]
    return [{"role": "assistant" if i % 2 else "user", "content": f"{i} {body}"} for i in range(max(size // 2000, 1))]


# ------------------------------------------------------------------ servers, in a process of their own

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        ingest = self.path.startswith("/v1/traces")
        if not ingest:
            time.sleep(0.05)
        body = b"" if ingest else json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf" if ingest else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def _serve(pipe) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    pipe.send(server.server_address[1])
    server.serve_forever()


# ------------------------------------------------------------------ one row

def _start(mode: str, port: int) -> None:
    if mode == "bare":
        return
    import zoroval
    redact, _, exporter = mode.partition("+")
    assert zoroval.init(api_key=KEY, ingest_url=f"http://127.0.0.1:{port}", instrument=["openai"],
                        redact="basic" if redact == "basic" else None)
    if exporter:
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

        class Nowhere(SpanExporter):
            def export(self, spans):
                return SpanExportResult.SUCCESS

        trace.get_tracer_provider().add_span_processor(BatchSpanProcessor(Nowhere()))


def _quantiles(values: list[float]) -> dict:
    values = sorted(values)
    return {"p50": values[len(values) // 2], "p99": values[min(len(values) - 1, int(len(values) * 0.99))],
            "max": values[-1]}


def _one_at_a_time(size: int, count: int) -> dict:
    import openai
    http = _httpx()
    seen: list[float] = []
    reply = json.dumps(REPLY).encode()

    def handler(request):
        seen.append(time.perf_counter())
        response = http.Response(200, content=reply, headers={"content-type": "application/json"})
        seen.append(time.perf_counter())
        return response

    client = openai.OpenAI(api_key="sk-test", base_url="http://fake.test/v1",
                           http_client=http.Client(transport=http.MockTransport(handler)))
    msgs = messages(size)
    completions = client.chat.completions
    traced = type(completions).create
    # Traced and untraced calls take turns, so both see the same machine and the same export thread.
    calls = {"traced": traced, "alone": getattr(traced, "__wrapped__", traced)}
    times: dict[str, list[float]] = {f"{part} {who}": [] for part in ("before", "after") for who in calls}
    for i in range(count + 5):
        for who, create in calls.items():
            seen.clear()
            start = time.perf_counter()
            create(completions, model="m", messages=msgs)
            end = time.perf_counter()
            if i >= 5:
                times[f"before {who}"].append((seen[0] - start) * 1000)
                times[f"after {who}"].append((end - seen[1]) * 1000)
            time.sleep(0.005)
    return {name: _quantiles(values) for name, values in times.items()}


def _threads(size: int, port: int, workers: int, each: int) -> dict:
    import openai
    client = openai.OpenAI(api_key="sk-test", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0)
    msgs = messages(size)
    took: list[float] = []

    def work() -> None:
        for _ in range(each):
            start = time.perf_counter()
            client.chat.completions.create(model="m", messages=msgs)
            took.append((time.perf_counter() - start) * 1000)
            time.sleep(0.02)

    pool = [threading.Thread(target=work) for _ in range(workers)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    return _quantiles(took)


def _asyncio(size: int, port: int, tasks: int, each: int) -> dict:
    import openai

    async def main() -> dict:
        client = openai.AsyncOpenAI(api_key="sk-test", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0)
        msgs = messages(size)
        took: list[float] = []
        lag: list[float] = []

        async def tick() -> None:
            while True:
                start = time.perf_counter()
                await asyncio.sleep(0.001)
                lag.append((time.perf_counter() - start) * 1000 - 1)

        async def work(offset: float) -> None:
            await asyncio.sleep(offset)
            for _ in range(each):
                start = time.perf_counter()
                await client.chat.completions.create(model="m", messages=msgs)
                took.append((time.perf_counter() - start) * 1000)
                await asyncio.sleep(0.05)

        ticker = asyncio.create_task(tick())
        await asyncio.gather(*(work(i * 0.1 / tasks) for i in range(tasks)))
        ticker.cancel()
        return {"call": _quantiles(took), "lag": _quantiles(lag)}

    return asyncio.run(main())


def _shapes(count: int) -> dict:
    """Whole-call time for other kinds of call, traced and untraced in turns."""
    import openai
    http = _httpx()
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "word "}, "finish_reason": None}]}
    events = (f"data: {json.dumps(chunk)}\n\n" * 500 + "data: [DONE]\n\n").encode()

    def handler(request):
        if json.loads(request.content).get("stream"):
            return http.Response(200, content=events, headers={"content-type": "text/event-stream"})
        return http.Response(200, json=REPLY)

    client = openai.OpenAI(api_key="sk-test", base_url="http://fake.test/v1",
                           http_client=http.Client(transport=http.MockTransport(handler)))
    completions = client.chat.completions
    traced = type(completions).create
    alone = getattr(traced, "__wrapped__", traced)
    reply = alone(completions, model="m", messages=messages(2000)).choices[0].message
    text = (TEXT * 5000)[:1_000_000]
    shapes = {
        "500-chunk stream": {"messages": messages(10_000), "stream": True},
        "one 1 MB message": {"messages": [{"role": "user", "content": text}]},
        "100 SDK replies in history": {"messages": [{"role": "user", "content": "hi"}, reply] * 100},
    }
    out = {}
    for name, kwargs in shapes.items():
        times: dict[str, list[float]] = {"traced": [], "alone": []}
        for i in range(count + 3):
            for who, create in (("traced", traced), ("alone", alone)):
                start = time.perf_counter()
                result = create(completions, model="m", **kwargs)
                if kwargs.get("stream"):
                    assert sum(1 for _ in result) == 500
                if i >= 3:
                    times[who].append((time.perf_counter() - start) * 1000)
                time.sleep(0.005)
        out[name] = {who: _quantiles(values) for who, values in times.items()}
    return out


def _httpx():
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    return httpx


def _row(kind: str, mode: str, label: str, port: int) -> dict:
    _start(mode, port)
    if kind == "shapes":
        return _shapes(30)
    size = SIZES[label]
    if kind == "single":
        return _one_at_a_time(size, 50)
    if kind == "threads":
        return _threads(size, port, 8, 10)
    return _asyncio(size, port, 8, 10)


# ------------------------------------------------------------------ report

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", nargs=4)
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.row:
        kind, mode, label, port = args.row
        out = _row(kind, mode, label, int(port))
        if mode != "bare":
            import zoroval
            status = zoroval.shutdown(30)
            out["sent"], out["dropped"], out["failed"] = (
                status["spans_exported"], status["spans_dropped"], status["spans_failed"])
            out["errors"] = sum(status[name] for name in ("internal_errors", "redact_errors", "unserializable_fields"))
        print(json.dumps(out))
        return

    parent, child = multiprocessing.Pipe()
    server = multiprocessing.Process(target=_serve, args=(child,), daemon=True)
    server.start()
    port = parent.recv()
    results: dict[str, dict] = {}
    for kind in ("single", "shapes", "threads", "asyncio"):
        for label in {"single": SIZES, "shapes": ("-",)}.get(kind, BUSY_SIZES):
            for mode in MODES:
                if (kind != "single" and mode.endswith("exporter")) or (kind == "shapes" and mode == "bare"):
                    continue
                run = subprocess.run([sys.executable, os.path.abspath(__file__), "--row", kind, mode, label, str(port)],
                                     capture_output=True, text=True, check=True)
                results[f"{kind}|{label}|{mode}"] = json.loads(run.stdout.splitlines()[-1])
    server.terminate()

    def cell(kind: str, label: str, mode: str, part: str = "") -> dict:
        row = results[f"{kind}|{label}|{mode}"]
        return row[part] if part else row

    print("One call at a time, median ms added (p99 of the traced call, p99 of the client in a process without Zoroval)")
    for label in SIZES:
        for mode in MODES[1:]:
            parts = []
            for part in ("before", "after"):
                ours, alone = cell("single", label, mode, part + " traced"), cell("single", label, mode, part + " alone")
                bare = cell("single", label, "bare", part + " alone")
                parts.append(f"{part} {ours['p50'] - alone['p50']:7.2f} ({ours['p99']:6.1f}, {bare['p99']:5.1f})")
            print(f"  {label:>6}  {mode:<15} {'   '.join(parts)}")
    print("Other calls, median ms added to the whole call (p99 traced, p99 alone)")
    for mode in MODES[1:3]:
        for name, row in results[f"shapes|-|{mode}"].items():
            if isinstance(row, dict):
                traced, alone = row["traced"], row["alone"]
                print(f"  {name:<27} {mode:<6} {traced['p50'] - alone['p50']:7.2f} ({traced['p99']:6.1f}, {alone['p99']:6.1f})")
    print("Many calls at once, whole call in ms (median / p99)")
    for label in BUSY_SIZES:
        for mode in MODES[:3]:
            threads, loop = cell("threads", label, mode), cell("asyncio", label, mode, "call")
            lag = cell("asyncio", label, mode, "lag")
            print(f"  {label:>6}  {mode:<15} threads {threads['p50']:6.1f} / {threads['p99']:6.1f}   "
                  f"asyncio {loop['p50']:6.1f} / {loop['p99']:6.1f}   loop lag p99 {lag['p99']:5.1f} max {lag['max']:5.1f}")
    lost = {name: f"{row['dropped']} dropped from a full queue, {row['failed']} failed, {row['sent']} sent"
            for name, row in results.items() if row.get("dropped") or row.get("failed")}
    print("Spans not delivered:", lost or "none")
    errors = {name: row["errors"] for name, row in results.items() if row.get("errors")}
    if errors:   # content that was not processed would make the numbers look better than they are
        print("Errors while processing content:", errors)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
