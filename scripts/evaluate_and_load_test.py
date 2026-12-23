#!/usr/bin/env python3
"""Lightweight functional evaluation and async load test for BullShip.

Runs completely offline using only stdlib + ``httpx`` (already in requirements.txt):
  1. 12-item functional benchmark through the real compiled LangGraph workflow
     (real ChromaDB BOFH vector store + real buzzword density scorer +
     deterministic telemetry fallbacks + structured-output-capable dummy LLM).
  2. 100-request async load test (concurrency=10) against FastAPI ``POST /api/generate``
     streaming SSE end-to-end in ``dummy`` mode.
  3. Optional 5-request real-LLM latency sample on cached ``local_smol`` GGUF
     (single completion baseline mirroring story generation).

Usage:
    python scripts/evaluate_and_load_test.py
    python scripts/evaluate_and_load_test.py --skip-real-llm
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
import statistics
import sys
import time
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.bull_ship.app import create_app
from app.bull_ship.graph.provider import build_graph
from app.bull_ship.graph.types import AuditDecision, IntentAnalysis
from app.bull_ship.llm.local import is_model_downloaded
from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.rag.store import get_store_length
from app.bull_ship.story.text import select_random_words, write_prompt
from app.bull_ship.tools.buzzword_density import calculate_buzzword_density as _buzzword_tool

# Real scoring logic wrapped as a plain callable (production nodes.py calls the
# @tool StructuredTool directly instead of .invoke({"text": draft})).
_BUZZWORD_FN = _buzzword_tool.func


# ---------------------------------------------------------------------------
# 12-item mini benchmark (10 new complaints + 2 follow-up edit turns)
# ---------------------------------------------------------------------------

PRIOR_DRAFT = (
    "We are actively mitigating an asynchronous upstream pipeline latency issue "
    "impacting service synchronization. Our infrastructure team is maintaining "
    "full stakeholder alignment and will share an update shortly."
)


@dataclass(frozen=True)
class EvalCase:
    case_id: int
    label: str
    user_message: str
    target_audience: str
    target_region: str
    is_followup: bool = False
    trigger_refinement: bool = False


EVAL_CASES: list[EvalCase] = [
    EvalCase(1, "Boardroom Wi-Fi outage", "The boardroom Wi-Fi died 5 minutes before the Q4 executive briefing.", "Executives", "eu-central-1"),
    EvalCase(2, "Slow remote VPN", "Remote staff report severe VPN slowdowns across Europe since morning.", "Remote Staff", "eu-west-1"),
    EvalCase(3, "Printer jam", "The 3rd-floor printer keeps jamming and dropping payroll print jobs.", "HR Team", "us-east-1", trigger_refinement=True),
    EvalCase(4, "Database lock", "Production checkout database is locked during peak lunch traffic.", "Client", "us-east-1"),
    EvalCase(5, "DNS resolution failure", "Internal DNS fails to resolve staging microservices after deployment.", "Tech Lead", "eu-central-1"),
    EvalCase(6, "CI/CD timeout", "Our CI/CD deployment pipeline timed out right before the client demo.", "Product Manager", "us-west-2", trigger_refinement=True),
    EvalCase(7, "Email bounce loop", "External client emails are stuck in a bounce loop with SPF errors.", "Account Manager", "eu-central-1"),
    EvalCase(8, "K8s CrashLoopBackOff", "The billing pod entered CrashLoopBackOff in production us-east-1.", "Engineering Manager", "us-east-1"),
    EvalCase(9, "SSO login outage", "Employees cannot authenticate through SSO after the certificate update.", "All Staff", "global"),
    EvalCase(10, "Cloud billing spike", "Autoscaling triggered 40 extra GPU nodes overnight and spiked the cloud bill.", "Finance Director", "us-east-1"),
    EvalCase(11, "Follow-up: shorter/polite", "Make the previous excuse shorter and more polite for our VP.", "VP Engineering", "us-east-1", is_followup=True),
    EvalCase(12, "Follow-up: soften jargon", "Soften the technical jargon and emphasize that root-cause analysis is underway.", "Client", "eu-central-1", is_followup=True),
]


# ---------------------------------------------------------------------------
# Deterministic dummy LLM adapter (implements with_structured_output)
# ---------------------------------------------------------------------------

class _StructuredRunnable:
    def __init__(self, schema: type[Any]) -> None:
        self._schema = schema

    def invoke(self, messages: list[BaseMessage] | str) -> Any:
        text = (
            messages[-1].content
            if isinstance(messages, list) and messages
            else str(messages)
        )
        if self._schema is IntentAnalysis:
            lowered = text.lower()
            is_followup = any(
                k in lowered for k in ("previous excuse", "soften the technical", "make it shorter")
            )
            return IntentAnalysis(
                is_followup_edit=is_followup,
                complaint_summary=text.replace("Latest message: ", "").strip()[:120],
                target_audience="Stakeholders",
                target_region="eu-central-1" if "europe" in lowered else "us-east-1",
            )
        if self._schema is AuditDecision:
            # Parse buzzword density injected by buzzword_auditor prompt
            score = 0.0
            for line in text.splitlines():
                if line.startswith("Buzzword Density:"):
                    try:
                        score = float(line.split(":", 1)[1].strip().rstrip("%"))
                    except ValueError:
                        score = 0.0
            passed = score >= 5.0
            feedback = (
                ""
                if passed
                else "Inject stronger infrastructure, latency, pipeline, and synchronization terms."
            )
            return AuditDecision(passed=passed, feedback=feedback)
        raise ValueError(f"Unsupported structured schema: {self._schema}")


class _DeterministicDummyLLM:
    """Offline chat model shim supporting ``with_structured_output`` for benchmarks."""

    def __init__(self, trigger_low_buzzword_first: bool = False) -> None:
        self._trigger_low_buzzword_first = trigger_low_buzzword_first
        self._invocations = 0

    def with_structured_output(self, schema: type[Any]) -> _StructuredRunnable:
        return _StructuredRunnable(schema)

    def invoke(self, messages: list[BaseMessage] | str) -> AIMessage:
        self._invocations += 1
        combined = " ".join(str(m.content) for m in messages) if isinstance(messages, list) else str(messages)

        # Intentionally return a plain draft on first synthesis for selected cases
        # so the buzzword_auditor -> refiner loop is genuinely exercised.
        if (
            self._trigger_low_buzzword_first
            and "Gathered Evidence:" in combined
            and self._invocations == 1
        ):
            return AIMessage(
                content="Sorry, things broke right now and we are looking at it. Please wait a bit."
            )

        if "Instructions / Feedback:" in combined:
            return AIMessage(
                content=(
                    "Thank you for your patience. We are actively resolving an upstream "
                    "infrastructure synchronization and pipeline latency anomaly to restore "
                    "scalable bandwidth and full stakeholder alignment."
                )
            )

        return AIMessage(
            content=(
                "We are experiencing transient upstream infrastructure latency affecting "
                "pipeline propagation and service synchronization. Teams are aligned on "
                "proactive mitigation to preserve capacity and bandwidth."
            )
        )


def _mock_github_invoke(_args: dict[str, Any]) -> str:
    return "GitHub Status: All Systems Operational (offline benchmark mock)"


def _mock_weather_invoke(_args: dict[str, Any]) -> str:
    return "Real-time weather: 14C, wind speed: 12 km/h (offline benchmark mock)"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def _format_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    return {
        "min": ordered[0],
        "mean": statistics.mean(ordered),
        "p50": _percentile(ordered, 50),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "max": ordered[-1],
    }


def _probe_structured_output_compatibility() -> None:
    print("\n=== Provider Structured-Output Compatibility Check ===")
    for provider in ("dummy", "online"):
        try:
            llm = ModelManager.get_llm(provider=provider, temperature=0.3)
            llm.with_structured_output(IntentAnalysis)
            print(f"- {provider}: supports with_structured_output()")
        except Exception as exc:
            print(f"- {provider}: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# 1. Functional Evaluation (12-item mini benchmark)
# ---------------------------------------------------------------------------

def run_functional_evaluation() -> dict[str, Any]:
    print("\n=== 1. Functional Evaluation (12-item Mini Benchmark, Dummy Mode) ===")
    graph = build_graph()
    store_len = get_store_length()
    print(f"ChromaDB BOFH store length: {store_len} excuses")

    successes = 0
    new_complaints_count = 0
    non_empty_bofh_count = 0
    followup_count = 0
    followup_routed_correctly = 0
    revisions: list[int] = []
    buzzword_scores: list[float] = []
    latencies_ms: list[float] = []
    samples: list[dict[str, Any]] = []

    mock_github_tool = MagicMock()
    mock_github_tool.invoke.side_effect = _mock_github_invoke
    mock_weather_tool = MagicMock()
    mock_weather_tool.invoke.side_effect = _mock_weather_invoke

    with (
        patch("app.bull_ship.graph.nodes.calculate_buzzword_density", _BUZZWORD_FN),
        patch("app.bull_ship.graph.nodes.check_github_status", mock_github_tool),
        patch("app.bull_ship.graph.nodes.check_local_weather_disruption", mock_weather_tool),
    ):
        for case in EVAL_CASES:
            dummy_llm = _DeterministicDummyLLM(
                trigger_low_buzzword_first=case.trigger_refinement
            )
            messages: list[BaseMessage] = []
            if case.is_followup:
                messages.append(HumanMessage(content="The staging cluster is down."))
                messages.append(AIMessage(content=PRIOR_DRAFT))
            messages.append(HumanMessage(content=case.user_message))

            t0 = time.perf_counter()
            with patch.object(ModelManager, "get_llm", return_value=dummy_llm):
                result = graph.invoke({"messages": messages})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            final_msg = result["messages"][-1] if result.get("messages") else None
            final_text = str(final_msg.content).strip() if isinstance(final_msg, AIMessage) else ""
            bofh_hits = result.get("bofh_excuses", [])
            rev_count = int(result.get("revision_count", 0))
            bz_score = float(result.get("buzzword_score", 0.0))

            ok = bool(final_text) and bz_score >= 5.0
            if ok:
                successes += 1
            revisions.append(rev_count)
            buzzword_scores.append(bz_score)

            if case.is_followup:
                followup_count += 1
                if result.get("is_followup_edit") and len(bofh_hits) == 0 and rev_count >= 1:
                    followup_routed_correctly += 1
            else:
                new_complaints_count += 1
                if len(bofh_hits) > 0:
                    non_empty_bofh_count += 1

            print(
                f"  [{case.case_id:02d}] {case.label:<26} | ok={str(ok):<5} "
                f"| bofh={len(bofh_hits)} | rev={rev_count} | buzz={bz_score:5.1f}% "
                f"| {elapsed_ms:6.1f} ms"
            )

            if case.case_id in (1, 3, 11):
                samples.append(
                    {
                        "label": case.label,
                        "input": case.user_message,
                        "output": final_text,
                        "bofh": bofh_hits[0] if bofh_hits else "(skipped - follow-up edit)",
                        "rev": rev_count,
                        "buzz": bz_score,
                    }
                )

    summary = {
        "total": len(EVAL_CASES),
        "success_rate_pct": (successes / len(EVAL_CASES)) * 100.0,
        "avg_revisions": statistics.mean(revisions),
        "avg_buzzword_score": statistics.mean(buzzword_scores),
        "bofh_retrieval_rate_pct": (
            (non_empty_bofh_count / new_complaints_count) * 100.0
            if new_complaints_count
            else 0.0
        ),
        "bofh_hits": non_empty_bofh_count,
        "new_complaints": new_complaints_count,
        "followup_accuracy_pct": (
            (followup_routed_correctly / followup_count) * 100.0
            if followup_count
            else 0.0
        ),
        "followup_ok": followup_routed_correctly,
        "followup_total": followup_count,
        "latency": _format_latency_stats(latencies_ms),
        "samples": samples,
    }

    print("\nSummary:")
    print(f"  Total Cases             : {summary['total']}")
    print(f"  Success Rate            : {summary['success_rate_pct']:.1f}% ({successes}/{summary['total']})")
    print(f"  Avg Revision Loops      : {summary['avg_revisions']:.2f}")
    print(f"  Avg Buzzword Score      : {summary['avg_buzzword_score']:.1f}%")
    print(f"  Non-empty BOFH Retrieval: {summary['bofh_retrieval_rate_pct']:.1f}% ({non_empty_bofh_count}/{new_complaints_count} new complaints)")
    print(f"  Follow-up Route Accuracy: {summary['followup_accuracy_pct']:.1f}% ({followup_routed_correctly}/{followup_count} follow-ups)")
    print(f"  Eval Latency (ms)       : p50={summary['latency']['p50']:.1f}, p95={summary['latency']['p95']:.1f}, mean={summary['latency']['mean']:.1f}")

    print("\nSample Input -> Output:")
    for s in samples:
        print(f"  - [{s['label']}] Input : {s['input']}")
        print(f"    BOFH  : {s['bofh']}")
        print(f"    Output: {s['output']} (rev={s['rev']}, buzz={s['buzz']:.1f}%)")

    return summary


# ---------------------------------------------------------------------------
# 2. Simplified Load Test (100 async requests, concurrency=10)
# ---------------------------------------------------------------------------

async def run_load_test(total_requests: int = 100, concurrency: int = 10) -> dict[str, Any]:
    print(
        f"\n=== 2. Load Test ({total_requests} async requests, concurrency={concurrency}, "
        "POST /api/generate, Dummy Mode) ==="
    )
    app = create_app()
    semaphore = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    event_counts: list[int] = []
    errors = 0

    payloads = [
        {"messages": [case.user_message]}
        for case in EVAL_CASES
        if not case.is_followup
    ]

    async def _send_one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal errors
        payload = payloads[idx % len(payloads)]
        async with semaphore:
            t0 = time.perf_counter()
            try:
                async with client.stream("POST", "/api/generate", json=payload) as resp:
                    if resp.status_code != 200 or not resp.headers.get("content-type", "").startswith("text/event-stream"):
                        errors += 1
                        return
                    data_events = 0
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            data_events += 1
                    if data_events == 0:
                        errors += 1
                        return
                    event_counts.append(data_events)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                errors += 1

    mock_github_tool = MagicMock()
    mock_github_tool.invoke.side_effect = _mock_github_invoke
    mock_weather_tool = MagicMock()
    mock_weather_tool.invoke.side_effect = _mock_weather_invoke

    with (
        patch.object(ModelManager, "get_llm", return_value=_DeterministicDummyLLM()),
        patch("app.bull_ship.graph.nodes.calculate_buzzword_density", _BUZZWORD_FN),
        patch("app.bull_ship.graph.nodes.check_github_status", mock_github_tool),
        patch("app.bull_ship.graph.nodes.check_local_weather_disruption", mock_weather_tool),
    ):
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Single warmup request to avoid cold-start distortion
                async with client.stream("POST", "/api/generate", json=payloads[0]) as resp:
                    async for _ in resp.aiter_lines():
                        pass

                wall_start = time.perf_counter()
                await asyncio.gather(*(_send_one(client, i) for i in range(total_requests)))
                wall_time_s = time.perf_counter() - wall_start

    stats = _format_latency_stats(latencies_ms)
    success_count = total_requests - errors
    rps = total_requests / wall_time_s if wall_time_s > 0 else 0.0
    avg_events = statistics.mean(event_counts) if event_counts else 0.0

    print("\n| Metric | Value |")
    print("| :--- | :--- |")
    print(f"| Total Requests | {total_requests} |")
    print(f"| Concurrency | {concurrency} |")
    print(f"| Success / Error | {success_count} / {errors} ({(success_count / total_requests) * 100:.1f}% OK) |")
    print(f"| Min Latency | {stats['min']:.1f} ms |")
    print(f"| Mean Latency | {stats['mean']:.1f} ms |")
    print(f"| Median (p50) | {stats['p50']:.1f} ms |")
    print(f"| p95 Latency | {stats['p95']:.1f} ms |")
    print(f"| p99 Latency | {stats['p99']:.1f} ms |")
    print(f"| Total Wall Time | {wall_time_s:.2f} s |")
    print(f"| Throughput | {rps:.2f} req/s |")
    print(f"| Avg SSE Events / Request | {avg_events:.1f} |")

    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "success": success_count,
        "errors": errors,
        "wall_time_s": wall_time_s,
        "rps": rps,
        "avg_events": avg_events,
        **stats,
    }


# ---------------------------------------------------------------------------
# 3. Small 5-request sample on a real local LLM (local_smol, if downloaded)
# ---------------------------------------------------------------------------

def run_real_llm_sample(num_requests: int = 5) -> dict[str, Any] | None:
    print(f"\n=== 3. Real LLM Sample ({num_requests} sequential calls, local_smol GGUF) ===")
    if not is_model_downloaded("local_smol"):
        print("Skipped: local_smol GGUF is not cached in ./model_cache.")
        return None

    t_load0 = time.perf_counter()
    llm = ModelManager.get_llm(provider="local_smol", temperature=0.7)
    load_s = time.perf_counter() - t_load0
    print(f"Loaded local_smol in {load_s:.2f} s")

    latencies_ms: list[float] = []
    errors = 0
    for i in range(num_requests):
        words = select_random_words()
        prompt = write_prompt(words).format_messages()
        t0 = time.perf_counter()
        try:
            resp = llm.invoke(prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            chars = len(str(resp.content))
            print(f"  [{i + 1}/{num_requests}] words={words} | chars={chars} | {elapsed_ms:.0f} ms")
        except Exception as exc:
            errors += 1
            print(f"  [{i + 1}/{num_requests}] ERROR: {type(exc).__name__}: {exc}")

    if not latencies_ms:
        return None
    stats = _format_latency_stats(latencies_ms)
    print(
        f"local_smol single-call latency (ms): min={stats['min']:.0f}, "
        f"mean={stats['mean']:.0f}, p50={stats['p50']:.0f}, p95={stats['p95']:.0f}"
    )
    return {"load_s": load_s, "errors": errors, "num_requests": num_requests, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="BullShip functional eval & load test")
    parser.add_argument("--requests", type=int, default=100, help="Total load-test requests")
    parser.add_argument("--concurrency", type=int, default=10, help="Async concurrency")
    parser.add_argument("--skip-real-llm", action="store_true", help="Skip 5-request local_smol sample")
    args = parser.parse_args()

    _probe_structured_output_compatibility()
    run_functional_evaluation()
    asyncio.run(run_load_test(total_requests=args.requests, concurrency=args.concurrency))
    if not args.skip_real_llm:
        run_real_llm_sample(num_requests=5)


if __name__ == "__main__":
    main()
