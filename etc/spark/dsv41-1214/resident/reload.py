#!/usr/bin/python3
"""Restart both idle TensorFold rank processes using the same sealed allocation.

Run on spark2 with the requested unit invocation and image. No port is opened
for coordination. Access requires docker on both machines. A cold restart of
the unit destroys the bank. Leave any active request alone.
"""
import argparse
import contextlib
import json
import re
import secrets
import selectors
import subprocess
import time
import urllib.error
import urllib.request

NAME = "DeepSeek-V4.1-Flash-1214"
UNIT = "dsv41-1214-tensorfold"
CONTAINER = "dsv41-1214-exl3-tf"
BASE = "http://127.0.0.1:8891"
URL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WORKER = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "yeowool@192.168.100.2"]
now = time.monotonic


def require(cond, reason):
    if not cond:
        raise RuntimeError(reason)


def read_json(path, body=None, timeout=3):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with URL.open(req, timeout=timeout) as f:
        return json.load(f)


def healthy():
    h = read_json("/health", timeout=1)
    return h["model"] == NAME and h["status"] == "ok" and not h["warming"] and h


def idle(holder):
    require(holder and holder["live"]["connections"] == holder["live"]["waiting"] == 0, "server busy")


def verify(invocation, image, public):
    def run(cmd):
        return subprocess.check_output(cmd, text=True, timeout=10).strip()
    unit = run(["systemctl", "--user", "show", UNIT, "-p", "InvocationID", "-p", "ActiveState", "-p", "NRestarts"])
    fields = dict(line.split("=", 1) for line in unit.splitlines())
    require(fields["InvocationID"] == invocation and fields["ActiveState"] == "active" and fields["NRestarts"] == "0", "wrong unit")
    ports = run(["ss", "-H", "-lnt", "sport = :8891"])
    require([r.split()[3] for r in ports.splitlines()] == [("0.0.0.0" if public else "127.0.0.1") + ":8891"], "unexpected listener")
    for host in ([], WORKER):
        name = run(host + ["docker", "inspect", "-f", "{{.Config.Image}}", CONTAINER])
        require(name == image, "unexpected image")
    info = next(m for m in read_json("/v1/models")["data"] if m["id"] == NAME)
    require(info["context_length"] == info["max_model_len"] == 400000, "context changed")
    idle(healthy())


@contextlib.contextmanager
def channels():
    with contextlib.ExitStack() as stack:
        procs = []
        for host in ([], WORKER):
            cmd = host + ["docker", "exec", "-i", CONTAINER, "/usr/bin/python3", "-I", "-B",
                          "/opt/tensorfold/bin/bank.py", "pipe"]
            p = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            procs.append(p)
            stack.callback(p.stdin.close)
        yield procs


def both(procs, action, ticket):
    payload = (action + " " + ticket + "\n").encode()
    for p in procs:
        p.stdin.write(payload)
        p.stdin.flush()
    data = [None, None]
    with selectors.DefaultSelector() as selector:
        for i, p in enumerate(procs):
            selector.register(p.stdout, selectors.EVENT_READ, i)
        until = now() + 15
        while selector.get_map():
            ready = selector.select(max(0, until - now()))
            require(ready, f"{action} timed out")
            for key, _ in ready:
                msg = key.fileobj.readline(4096)
                require(msg, f"lost rank {key.data} on {action}")
                data[key.data] = json.loads(msg)
                selector.unregister(key.fileobj)
    for item in data:
        require("error" not in item, f"rank rejected {action}: {item.get('error')}")
    return data


def replace(procs, inv, image, public, issued):
    ticket = secrets.token_hex(16)
    status = both(procs, "status", ticket)
    require(all(r["pid"] and r["layout"] and not r["armed"] for r in status), "rank unavailable")
    old = [r["pid"] for r in status]
    # The caller has just checked the unit, both images, the port and idle
    # state. Recheck after opening both control channels and again immediately
    # before stopping. A public listener requires traffic drained in advance.
    idle(healthy())
    if public:
        time.sleep(2)
    started = now()
    try:
        check = both(procs, "prepare", ticket)
        require([r["pid"] for r in check] == old, "concurrent change")
        idle(healthy())
    except Exception:
        with contextlib.suppress(Exception):
            both(procs, "cancel", ticket)
        raise
    stop = now()
    stopped = both(procs, "stop", ticket)
    require(all(r["pid"] is None and r["armed"] for r in stopped), "rank still running")
    offline = now()
    fresh = both(procs, "start", ticket)
    launch = now()
    for previous, current in zip(status, fresh):
        require(previous["layout"] == current["layout"] and previous["source"] == current["source"], "identity changed")
        require(current["generation"] == previous["generation"]+1 and previous["pid"] != current["pid"], "not replaced")
    print(json.dumps(dict(stopped=old, started=[r["pid"] for r in fresh], seconds=round(launch-stop, 3))), flush=True)
    until = now()+90
    while now()<until:
        try:
            if healthy():
                break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(.025)
    else:
        raise TimeoutError("rank did not reach health")
    ready = now()
    # Real inference catches a responsive listener with broken collectives.
    text = "A carton contains 17 boxes of 13 pencils. 29 pencils are removed. How many remain? Answer only with the integer."
    reply = read_json("/v1/chat/completions", dict(model=NAME, messages=[dict(role="user",content=text)], temperature=0,
                    max_tokens=100, chat_template_kwargs={"enable_thinking":False}), timeout=50)
    answered = now()
    message = reply["choices"][0]
    answer = message["message"]["content"].strip()
    require(message["finish_reason"] == "stop" and answer == "192" and reply["model"] == NAME, "wrong answer")
    verify(inv, image, public)
    print(json.dumps(dict(old=old, new=[r["pid"] for r in fresh], generation=fresh[0]["generation"],
               prepare_s=stop-started, stop_s=offline-stop, launch_s=launch-offline, load_s=ready-offline,
               stop_to_health_s=ready-stop, full_s=ready-started, first_reply_s=answered-ready,
               full_to_reply_s=answered-started, preflight_s=started-issued, checked_s=now()-issued,
               answer=answer, requests=reply["usage"])), flush=True)


if __name__ == "__main__":
    issued = now()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("invocation")
    parser.add_argument("image")
    parser.add_argument("--public", action="store_true", help="only with verified fallback and idle gateway")
    parser.add_argument("--check", action="store_true", help="verify only, leave both ranks untouched")
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{32}", args.invocation), "need unit invocation")
    verify(args.invocation, args.image, args.public)
    with channels() as pair:
        if args.check:
            print(json.dumps(both(pair, "status", "-")))
        else:
            replace(pair, args.invocation, args.image, args.public, issued)
