#!/usr/bin/env python3
"""Run on an idle Spark head bound to loopback for private testing. Compare fresh short, long and near-limit retrievals."""
import argparse
import json
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.request import ProxyHandler, Request, build_opener

API = "http://127.0.0.1:8891"
MODEL = "DeepSeek-V4.1-Flash-1214"
PAIR = (("TEAL-7821", 8801), ("LIME-3405", 15201))
FOUR = (("PLUM-6238", 1265), ("SAGE-4592", 12063), ("ROSE-5307", 24139), ("GOLD-9218", 36208))
SHORT = (
    (1214, 3300, "AZURE-5803", 1100, 33030),
    (3853, 3300, "ORCHID-3905", 302, 33031),
    (6914, 3400, "AMBER-6437", 1862, 34030),
    (8657, 3500, "JADE-1980", 3000, 35030),
)


def manifest(seed, count, code, offset, *, at_limit=False):
    rng = random.Random(seed)
    lines = [f"Box {j:05d} contains parcel {rng.randrange(1000000):06d}." for j in range(count)]
    lines.insert(offset, f"The fox's unique delivery code is {code}.")
    if at_limit:
        lines.append("The last box is now listed.")
    lines.append("What is the fox's delivery code? Output only the code.")
    return "\n".join(lines)


def request(message, budget, stream):
    payload = dict(
        model=MODEL, messages=[dict(role="user", content=message)], temperature=0,
        max_tokens=budget, chat_template_kwargs={"enable_thinking": False},
    )
    if stream:
        payload.update(stream=True, return_progress=True, stream_options={"include_usage": True})
    return json.dumps(payload).encode()


def case(i, near_limit, budget, *, fill=False):
    code, offset = (FOUR if near_limit else PAIR)[i]
    seed = (80244720 if near_limit else 954957) + i
    body = manifest(seed, 39791 if near_limit else 26700, code, offset, at_limit=near_limit)
    if fill:
        # Same rendered length as the retrieval question with the pinned tokenizer.
        body = body.rsplit("\n", 1)[0] + "\nCount from 1 to 5000. List every number."
        code = None
    return code, request(f"Manifest {i}\n{body}", budget, True)


def short_cases(budget):
    passed = 0
    for seed, count, code, offset, tokens in SHORT:
        idle()
        data = request(manifest(seed, count, code, offset), budget, False)
        req = Request(API + "/v1/chat/completions", data, {"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"]["content"].strip()
        usage = result["usage"]
        good = (
            result["model"] == MODEL and choice["finish_reason"] == "stop" and answer == code
            and usage["prompt_tokens"] == tokens and usage["prompt_tokens_details"]["cached_tokens"] == 0
        )
        print(json.dumps(dict(seed=seed, expected=code, answer=answer, finish=choice["finish_reason"],
                              usage=usage, passed=good)), flush=True)
        passed += good
    return 0 if passed == len(SHORT) else 1


def load():
    with build_opener(ProxyHandler({})).open(API + "/metrics", timeout=8) as resp:
        gauges = {
            line.split()[0]: int(float(line.split()[1]))
            for line in resp.read().decode().splitlines()
            if line.startswith("tensorfold:requests_")
        }
    return gauges["tensorfold:requests_running"], gauges["tensorfold:requests_waiting"]


def idle():
    listeners = subprocess.check_output(["ss", "-H", "-ltn", "sport = :8891"], text=True)
    if [row.split()[3] for row in listeners.splitlines()] != ["127.0.0.1:8891"]:
        raise RuntimeError("Use a private head listening on 127.0.0.1:8891")
    with build_opener(ProxyHandler({})).open(API + "/health", timeout=5) as resp:
        h = json.load(resp)
    if h["status"] != "ok" or h["warming"] or h["model"] != MODEL or h["max_batch_size"] != 4:
        raise RuntimeError("Expected a ready DeepSeek 1214 head with four slots")
    if h["live"]["connections"] or h["live"]["waiting"] or load() != (0, 0):
        raise RuntimeError("Serving traffic, defer this test")


def run(job, start, tokens, *, reuse=False):
    expected, data = job
    req = Request(API + "/v1/chat/completions", data, {"Content-Type": "application/json"})
    client = build_opener(ProxyHandler({}))
    parts, usage, finish, complete = [], {}, None, False
    processed, progress, cached, total = 0, 0, None, None
    start.wait(timeout=30)
    t0 = time.monotonic()
    with client.open(req, timeout=2700) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                complete = True
                break
            event = json.loads(chunk)
            if "error" in event or event.get("model", MODEL) != MODEL:
                raise RuntimeError(event)
            p = (event.get("tensorfold") or {}).get("progress")
            if p:
                if not (processed < p["done"] <= p["total"] and 0 <= p["cached"] <= p["done"]):
                    raise ValueError(p)
                if total is not None and (total != p["total"] or cached != p["cached"]):
                    raise ValueError(p)
                if not reuse and p["cached"]:
                    raise ValueError("Expected a fresh prompt")
                if reuse and p["cached"] < tokens - 512:
                    raise ValueError(p)
                processed, cached, total = p["done"], p["cached"], p["total"]
                progress += 1
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                parts.append(choice["delta"].get("content") or "")
                finish = choice.get("finish_reason") or finish
    answer = "".join(parts).strip()
    good_stream = (
        complete and usage.get("prompt_tokens") == processed == total == tokens
        and usage["total_tokens"] <= 400000 and (reuse or progress > 3)
        and usage["prompt_tokens_details"]["cached_tokens"] == cached
    )
    if expected is None:
        full = (
            good_stream and finish == "length" and usage["completion_tokens"] == 2048
            and usage["total_tokens"] == 400000
            and answer.replace(",", " ").split()[:10] == [str(n) for n in range(1, 11)]
        )
        print(json.dumps(dict(full=full, finish=finish, progress=progress, cached=cached, usage=usage,
                              seconds=round(time.monotonic() - t0, 2))), flush=True)
        return full
    print(json.dumps(dict(
        expected=expected, answer=answer, exact=answer == expected, contains=expected in answer,
        finish=finish, done=complete, progress=progress, cached=cached, usage=usage,
        seconds=round(time.monotonic() - t0, 2),
    )), flush=True)
    return good_stream and finish == "stop" and answer == expected


def batch(jobs, length, *, reuse=False):
    idle()
    start = threading.Barrier(len(jobs))
    with ThreadPoolExecutor(len(jobs)) as pool:
        results = [pool.submit(run, job, start, length, reuse=reuse) for job in jobs]
        peak = 0
        while wait(results, timeout=0.05 if reuse else 2).not_done:
            try:
                running, _ = load()
            except (TimeoutError, OSError):
                continue
            peak = max(peak, running)
        passed = [future.result() for future in results]
    print(json.dumps(dict(peak=peak, passed=sum(passed), requests=len(jobs))), flush=True)
    return all(passed) and peak == len(jobs)


def turnover():
    # Different first lines force six new prefixes after the original six.
    jobs = []
    for i, (code, offset) in enumerate((
        ("SAGE-1725", 13610), ("GOLD-7506", 30830), ("GOLD-8319", 409),
        ("PLUM-2879", 20000), ("SAGE-8437", 27113), ("ROSE-2951", 39503),
    )):
        body = manifest(12719216 + i, 39791, code, offset, at_limit=True)
        jobs.append((code, request(f"Manifest {i + 4}\n{body}", 2048, True)))
    if not batch(jobs[:2], 397952) or not batch(jobs[2:], 397952):
        return False
    for job in jobs:
        idle()
        if not run(job, threading.Barrier(1), 397952, reuse=True):
            return False
    return True


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--near-limit", action="store_true", help="four concurrent 397,952-token streams")
    mode.add_argument("--fill", action="store_true",
                      help="reuse the four near-limit prefixes and fill all 400,000 positions each")
    mode.add_argument("--turnover", action="store_true",
                      help="after --fill, add six new conversations and verify their cached answers")
    mode.add_argument("--short", action="store_true", help="four sequential short, non-streaming controls")
    mode.add_argument("--reuse", nargs="?", const=1, metavar="ROUNDS", type=int,
                      help="repeat the same two and four requests from RAM after both cold runs")
    parser.add_argument("--serial", action="store_true", help="with --reuse, submit one stream at a time")
    parser.add_argument("--budget", type=int, choices=(30, 2048), default=2048)
    args = parser.parse_args()
    if args.serial and args.reuse is None:
        parser.error("--serial requires --reuse")
    if (args.fill or args.turnover) and args.budget != 2048:
        parser.error("--fill and --turnover require a 2,048-token reply budget")
    idle()
    if args.turnover:
        return 0 if turnover() else 1
    if args.fill:
        jobs = [case(i, True, args.budget, fill=True) for i in range(4)]
        return 0 if batch(jobs, 397952, reuse=True) else 1
    if args.reuse is not None:
        if args.reuse < 1:
            parser.error("--reuse requires at least one round")
        groups = [([case(i, near, args.budget) for i in range(n)], tokens)
                  for near, n, tokens in [(False, 2, 267035), (True, 4, 397952)]]
        for index in range(args.reuse):
            for jobs, length in groups:
                random.Random(1214 + index).shuffle(jobs)
                if args.serial:
                    for job in jobs:
                        idle()
                        if not run(job, threading.Barrier(1), length, reuse=True):
                            return 1
                elif not batch(jobs, length, reuse=True):
                    return 1
            print(json.dumps(dict(round=index + 1, seconds=round(time.monotonic() - started, 3))), flush=True)
            started = time.monotonic()
        return 0
    if args.short:
        return short_cases(args.budget)
    count, tokens = (4, 397952) if args.near_limit else (2, 267035)
    jobs = [case(i, args.near_limit, args.budget) for i in range(count)]
    return 0 if batch(jobs, tokens) else 1


if __name__ == "__main__":
    raise SystemExit(main())
