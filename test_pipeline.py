# test_pipeline.py  ── Complete production test suite

import httpx
import time
import sys

BASE_URL = "http://localhost:8000/api/v1/agent"
ROOT_URL = "http://localhost:8000"
TIMEOUT  = 180.0

def print_section(title):
    print(f"\n{'═'*62}\n  {title}\n{'═'*62}")

def ok(msg):  print(f"  ✅ {msg}")
def fail(msg): print(f"  ❌ {msg}")
def info(msg): print(f"  ℹ️  {msg}")

def score_bar(score):
    filled = int(score)
    return f"[{'█'*filled}{'░'*(10-filled)}] {score:.1f}/10"

passed_tests = []
failed_tests = []

def assert_ok(name, condition, detail=""):
    if condition:
        ok(f"{name}")
        passed_tests.append(name)
    else:
        fail(f"{name} {detail}")
        failed_tests.append(name)


# ─────────────────────────────────────────────────────────────────────────────

def test_health():
    print_section("HEALTH & READINESS")

    # Quick health
    r = httpx.get(f"{ROOT_URL}/api/v1/health", timeout=5)
    assert_ok("Quick health check", r.status_code == 200)
    d = r.json()
    info(f"Status={d.get('status')} uptime={d.get('uptime_s')}s")

    # Readiness
    r2 = httpx.get(f"{ROOT_URL}/api/v1/health/ready", timeout=5)
    assert_ok("Readiness check", r2.status_code == 200)

    # Full health dashboard
    r3 = httpx.get(f"{ROOT_URL}/api/v1/health/full", timeout=60)
    assert_ok("Full health check (HTTP 200)", r3.status_code == 200)
    d3 = r3.json()
    assert_ok("Groq component healthy",
              d3["components"]["groq_llm"]["status"] == "healthy",
              f"got: {d3['components']['groq_llm']}")
    assert_ok("Memory component healthy",
              d3["components"]["memory"]["status"] == "healthy")

    info(f"Groq latency : {d3['components']['groq_llm'].get('latency_ms')}ms")
    info(f"Mem  latency : {d3['components']['memory'].get('latency_ms')}ms")
    info(f"Disk free    : {d3['system']['disk'].get('free_gb')}GB")
    info(f"Check time   : {d3['total_check_ms']}ms")


def test_middleware():
    print_section("MIDDLEWARE")

    r = httpx.get(f"{ROOT_URL}/api/v1/health", timeout=5)

    # Request tracking
    assert_ok("X-Request-ID header present",
              "x-request-id" in r.headers,
              f"headers: {dict(r.headers)}")
    assert_ok("X-Response-Time header present",
              "x-response-time" in r.headers)

    req_id  = r.headers.get("x-request-id", "")
    resp_ms = r.headers.get("x-response-time", "")
    info(f"Request ID     : {req_id}")
    info(f"Response time  : {resp_ms}")


def test_pipeline_run():
    print_section("PIPELINE RUN")

    query = "What are the key differences between SQL and NoSQL databases?"
    print(f"  Query: {query}\n")

    t = time.time()
    r = httpx.post(
        f"{BASE_URL}/run",
        json={"query": query, "use_cache": False, "max_retries": 1},
        timeout=TIMEOUT,
    )
    elapsed = time.time() - t

    assert_ok("HTTP 200 response", r.status_code == 200, r.text[:200])

    d = r.json()
    assert_ok("Pipeline success",   d.get("success") is True)
    assert_ok("Has run_id",         bool(d.get("run_id")))
    assert_ok("Has session_id",     bool(d.get("session_id")))
    assert_ok("Has final_answer",   bool(d.get("final_answer")))
    assert_ok("Has score",          isinstance(d.get("score"), (int, float)))
    assert_ok("Has steps",          len(d.get("steps", [])) >= 2)
    assert_ok("Score >= 0",         d.get("score", -1) >= 0)

    info(f"Score    : {score_bar(d['score'])}")
    info(f"Grade    : {d.get('grade','?').upper()}")
    info(f"Retries  : {d.get('retry_count', 0)}")
    info(f"Duration : {d.get('total_duration_s', 0):.1f}s")
    info(f"Steps    : {[s['step'] for s in d.get('steps', [])]}")
    print(f"\n  Answer preview:")
    print(f"  {'─'*55}")
    print(f"  {d['final_answer'][:350].replace(chr(10), chr(10)+'  ')}")
    print(f"  {'─'*55}")

    return d.get("session_id")


def test_memory(session_id: str):
    print_section("MEMORY CONTINUITY")

    # Follow-up in same session
    r = httpx.post(
        f"{BASE_URL}/run",
        json={
            "query":      "Which one would you recommend for a startup and why?",
            "session_id": session_id,
            "use_cache":  False,
        },
        timeout=TIMEOUT,
    )
    assert_ok("Follow-up in same session (HTTP 200)", r.status_code == 200)
    assert_ok("Same session ID returned",
              r.json().get("session_id") == session_id)
    info(f"Follow-up answer: {r.json()['final_answer'][:150]}...")

    # Check history stored
    rh = httpx.get(f"{BASE_URL}/memory/session/{session_id}", timeout=10)
    assert_ok("Session history retrievable", rh.status_code == 200)
    hist = rh.json()
    assert_ok("At least 4 messages stored",
              hist["summary"]["message_count"] >= 4)
    info(f"Messages in session: {hist['summary']['message_count']}")


def test_cache():
    print_section("RESEARCH CACHE")

    query = "Explain what an API is in simple terms"

    # Cold request
    t1 = time.time()
    r1 = httpx.post(f"{BASE_URL}/run",
                    json={"query": query, "use_cache": True}, timeout=TIMEOUT)
    d1 = time.time() - t1

    # Warm request (should be cached)
    t2 = time.time()
    r2 = httpx.post(f"{BASE_URL}/run",
                    json={"query": query, "use_cache": True}, timeout=TIMEOUT)
    d2 = time.time() - t2

    assert_ok("Cold request succeeded",  r1.status_code == 200)
    assert_ok("Warm request succeeded",  r2.status_code == 200)
    assert_ok("Cache hit on 2nd request", r2.json().get("from_cache") is True)

    speedup = d1 / d2 if d2 > 0 else 1
    info(f"Cold : {d1:.1f}s | Warm : {d2:.1f}s | Speedup : {speedup:.1f}x")


def test_stats():
    print_section("PIPELINE STATS")
    r = httpx.get(f"{BASE_URL}/stats", timeout=10)
    assert_ok("Stats endpoint (HTTP 200)", r.status_code == 200)
    d = r.json()
    info(f"Sessions : {d.get('total_sessions', 0)}")
    info(f"Messages : {d.get('total_messages', 0)}")
    info(f"Cache    : {d.get('cache_entries', 0)} entries, {d.get('cache_hits', 0)} hits")


def test_error_handling():
    print_section("ERROR HANDLING")

    # Empty query should fail validation
    r = httpx.post(f"{BASE_URL}/run",
                   json={"query": "ab"},   # Too short (min_length=3)
                   timeout=10)
    assert_ok("Short query rejected (422)", r.status_code == 422)
    info(f"Validation error: {r.json()['detail'][0]['msg']}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 AUTONOMOUS AI AGENT — PRODUCTION TEST SUITE")
    print(f"   Target: {ROOT_URL}\n")

    test_health()
    test_middleware()
    session_id = test_pipeline_run()
    if session_id:
        test_memory(session_id)
    test_cache()
    test_stats()
    test_error_handling()

    # ── Final Report ──────────────────────────────────────
    print_section("TEST REPORT")
    total = len(passed_tests) + len(failed_tests)
    print(f"  Passed : {len(passed_tests)}/{total}")
    print(f"  Failed : {len(failed_tests)}/{total}")

    if failed_tests:
        print(f"\n  Failed tests:")
        for t in failed_tests:
            print(f"    ✗ {t}")
        sys.exit(1)
    else:
        print(f"\n  🎉 All {total} tests passed!")
        sys.exit(0)

# Add to test_pipeline.py

def test_tools():
    print_section("TOOL TESTS")

    # Check which tools are available
    r = httpx.get(f"{BASE_URL}/tools", timeout=10.0)
    assert_ok("Tools endpoint", r.status_code == 200)
    data = r.json()

    print(f"\n  Registered tools: {data['total_tools']}")
    for tool in data["tools"]:
        avail = "✅" if tool.get("available", True) else "⚠️  (needs API key)"
        print(f"    {avail} {tool['name']}")

    # Test Wikipedia (no API key needed)
    print(f"\n  Testing Wikipedia tool...")
    r2 = httpx.post(
        f"{BASE_URL}/research",
        json={"query": "What is the history of artificial intelligence?"},
        timeout=60.0,
    )
    assert_ok("Wikipedia research", r2.status_code == 200)
    d2 = r2.json()
    print(f"    Synthesis: {d2.get('synthesis','')[:120]}...")

    # Test ArXiv (no API key needed)
    print(f"\n  Testing ArXiv tool...")
    r3 = httpx.post(
        f"{BASE_URL}/research",
        json={"query": "attention is all you need transformer paper"},
        timeout=60.0,
    )
    assert_ok("ArXiv research", r3.status_code == 200)
    d3 = r3.json()
    print(f"    Synthesis: {d3.get('synthesis','')[:120]}...")

    # Full pipeline with new tools
    print(f"\n  Testing full pipeline with new tools...")
    r4 = httpx.post(
        f"{BASE_URL}/run",
        json={"query": "What is retrieval augmented generation and what papers introduced it?"},
        timeout=180.0,
    )
    assert_ok("Full pipeline with new tools", r4.status_code == 200)
    d4 = r4.json()
    print(f"    Score: {score_bar(d4.get('score', 0))}")
    print(f"    Grade: {d4.get('grade','').upper()}")


# Add to the __main__ block:
# test_tools()