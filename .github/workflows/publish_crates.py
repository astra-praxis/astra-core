#!/usr/bin/env python3
"""Publish all workspace crates to crates.io in dependency order.

Called by release.yml on v* tags. Idempotent: crates whose version is
already on crates.io are skipped, so re-running a failed tag is safe.
Retries transient registry failures (fresh publishes need a moment to
become downloadable for dependents' verification builds).

DRY_RUN=1 packages and verifies each crate but skips upload (no token
needed). Note: in dry-run mode dependents of unpublished crates fail
their verification build because the registry has no such version yet —
that is expected; only the leaf-crate order/packaging is validated.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

DRY_RUN = os.environ.get("DRY_RUN") == "1"
# PUBLISH_NO_VERIFY=1：跳过验证构建（--no-verify）。镜像索引滞后于 crates.io 时，
# 依赖解析拿不到刚发布的版本会假性失败；发布内容与已过全量测试的 tag 一致时可跳过
NO_VERIFY = os.environ.get("PUBLISH_NO_VERIFY") == "1"
# PUBLISH_ALLOW_DIRTY=1：允许工作树含未提交改动时打包（--allow-dirty），
# 仅限本地发版；CI 工作树始终干净，不会设置此项
ALLOW_DIRTY = os.environ.get("PUBLISH_ALLOW_DIRTY") == "1"
UA = "astra-core-release-ci (github.com/astra-praxis/astra-core)"
ATTEMPTS = 3
RETRY_WAIT_SECS = 20
INTER_PUBLISH_WAIT_SECS = 3


def run(cmd):
    return subprocess.run(cmd, text=True, capture_output=True)


def published_version(name):
    """Max version currently on crates.io, or None when the crate is new."""
    req = urllib.request.Request(
        f"https://crates.io/api/v1/crates/{name}",
        headers={"User-Agent": UA},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)["crate"]["max_version"]
    except Exception:
        return None


def main():
    meta = json.loads(
        run(["cargo", "metadata", "--no-deps", "--format-version", "1"]).stdout
    )
    pkgs = {p["name"]: p for p in meta["packages"]}

    # Topological order over workspace-internal path dependencies: every
    # dependency is on crates.io before its dependent gets verified/published.
    order, state = [], {}

    def visit(name):
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            sys.exit(f"dependency cycle at {name}")
        state[name] = "visiting"
        for dep in pkgs[name]["dependencies"]:
            if dep.get("path") and dep["name"] in pkgs:
                visit(dep["name"])
        state[name] = "done"
        # metadata: publish is null when unrestricted, [] for publish = false
        if pkgs[name].get("publish") != []:
            order.append(name)

    for name in pkgs:
        visit(name)

    print("Publish order:", " -> ".join(order))
    failures = []
    for name in order:
        local = pkgs[name]["version"]
        if not DRY_RUN:
            remote = published_version(name)
            if remote == local:
                print(f"== {name} {local} already on crates.io, skipping")
                continue
        # --registry crates-io：本机/CI 若配了 source replacement（镜像），publish 必须显式指定 crates.io
        cmd = ["cargo", "publish", "-p", name, "--registry", "crates-io"]
        if DRY_RUN:
            cmd.append("--dry-run")
        if NO_VERIFY:
            cmd.append("--no-verify")
        if ALLOW_DIRTY:
            cmd.append("--allow-dirty")
        for attempt in range(1, ATTEMPTS + 1):
            proc = run(cmd)
            out = proc.stdout + proc.stderr
            if proc.returncode == 0:
                print(f"OK {name} {local}")
                break
            if "already" in out and ("upload" in out or "exist" in out):
                print(f"OK {name} {local} (already on crates.io)")
                break
            tail = "\n".join(out.strip().splitlines()[-6:])
            print(f"RETRY {name} attempt {attempt}/{ATTEMPTS} failed:\n{tail}")
            if attempt < ATTEMPTS:
                time.sleep(RETRY_WAIT_SECS)
        else:
            failures.append(name)
        time.sleep(INTER_PUBLISH_WAIT_SECS)

    if failures:
        sys.exit("publish failed for: " + ", ".join(failures))
    print("done")


if __name__ == "__main__":
    main()
