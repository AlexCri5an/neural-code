"""Run curated McEval-Hard assertion suites in the official McEval Docker image.

The McEval repository publishes a multilingual runtime image for evaluation.
This adapter runs this project's curated Python assertion suites in that image;
it does not claim to invoke McEval's separate full benchmark scoring scripts.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import textwrap
import uuid

FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)
CODE_START_RE = re.compile(r"^(?:def |class |import |from |@)")
DEFAULT_IMAGE = (
    "multilingualnlp/mceval@sha256:4735da5db683f96aef4b3d849881fa7ddf865a480ce55287f0019b4f377c52a5"
)
DEFAULT_PLATFORM = "linux/amd64"
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MEMORY = "1g"

_CONTAINER_SCRIPT = r"""import contextlib, datetime, io, itertools, json, math, re, sys
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import collections
except ImportError:
    collections = None
try:
    import networkx
except ImportError:
    networkx = None

request = json.loads(sys.stdin.read())
scope = {
    "__builtins__": __builtins__, "math": math, "re": re,
    "itertools": itertools, "datetime": datetime, "timedelta": timedelta,
    "collections": collections, "networkx": networkx,
    "List": List, "Tuple": Tuple, "Dict": Dict, "Set": Set,
    "Union": Union, "Optional": Optional, "Any": Any, "Callable": Callable,
}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(request["full_code"], scope)
    result = {"passed": True, "error": "PASSED"}
except AssertionError as error:
    result = {"passed": False, "error": f"AssertionError: {error}"}
except BaseException as error:
    result = {"passed": False, "error": f"{type(error).__name__}: {error}"}
print("MCEVAL_RESULT=" + json.dumps(result))
"""


#accept either tagged output or a plain code block
def extract_code(response: str) -> str:
    """Extract code from a tagged/fenced response or return an empty string."""
    blocks = FENCE_RE.findall(response)
    if blocks:
        return textwrap.dedent(blocks[-1]).strip()
    lines = response.splitlines()
    for index, line in enumerate(lines):
        if CODE_START_RE.match(line):
            return textwrap.dedent("\n".join(lines[index:])).strip()
    return ""


#let local runs override the container defaults
def _setting(name: str, default: str) -> str:
    return os.getenv(name, default)


#always remove the temporary container after the test finishes
def execute(
    generated_code: str,
    test_suite: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Execute one solution and assertion suite in a restricted Docker container.

    The container has no network, a read-only root filesystem, a bounded tmpfs,
    resource limits, no Linux capabilities, and no host mounts. Docker daemon
    access remains a host-level trust boundary.
    """
    clean = extract_code(generated_code) or generated_code.strip()
    if not clean:
        return False, "NoCodeExtracted: response contained no executable code"
    if timeout_seconds < 1:
        return False, "ConfigurationError: timeout_seconds must be positive"

    image = _setting("MCEVAL_DOCKER_IMAGE", DEFAULT_IMAGE)
    platform = _setting("MCEVAL_DOCKER_PLATFORM", DEFAULT_PLATFORM)
    memory = _setting("MCEVAL_DOCKER_MEMORY", DEFAULT_MEMORY)
    container_name = f"neural-code-mceval-{uuid.uuid4().hex[:12]}"
    payload = json.dumps({"full_code": clean + "\n\n" + test_suite})
    command = [
        "docker",
        "run",
        "--rm",
        "--interactive",
        "--name",
        container_name,
        "--platform",
        platform,
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--memory",
        memory,
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--user",
        "1000:1000",
        "--entrypoint",
        "python3",
        image,
        "-c",
        _CONTAINER_SCRIPT,
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(input=payload, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        subprocess.run(
            ["docker", "rm", "--force", container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        return False, f"TimeoutError: container exceeded {timeout_seconds} seconds"

    marker = "MCEVAL_RESULT="
    result_lines = [line for line in stdout.splitlines() if line.startswith(marker)]
    if process.returncode != 0:
        detail = (
            stderr.strip() or stdout.strip() or f"docker exited with status {process.returncode}"
        )
        return False, f"ContainerError: {detail[-2000:]}"
    if not result_lines:
        return False, "ContainerError: evaluator did not return a result marker"
    try:
        result = json.loads(result_lines[-1][len(marker) :])
    except json.JSONDecodeError as error:
        return False, f"ContainerError: invalid evaluator result ({error})"
    return bool(result["passed"]), str(result["error"])
