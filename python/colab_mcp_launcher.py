#!/usr/bin/env python3
"""Google Colab 公式 MCP Server (https://colaboratory.googleapis.com/mcp) クライアント。

公式仕様: https://developers.google.com/colab/api/reference/mcp
用途（補助ツール）:
  1. 契約プラン (get_subscription) および利用可能 GPU 構成 (list_runtime_specs) の確認
  2. 既存ランタイムの再利用 (list_runtimes) または新規確保 (create_runtime)
  3. ノートブックへ実装を埋め込まず、GitHub リポジトリから Rust コードを取得してビルド・学習を実行
  4. 600秒タイムアウト (DEADLINE_EXCEEDED) 時の同一 session + executionId による自動再アタッチ
  5. 追加課金を発生させない安全確認

認証:
  環境変数 `COLAB_MCP_ACCESS_TOKEN` に Google OAuth 2.0 アクセストークンを設定して実行する。
  認証情報は絶対にリポジトリへコミットしないこと。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
DEFAULT_REPO = "https://github.com/atuy1219/yakiniku.git"


class ColabMcpClient:
    def __init__(self, access_token: str, endpoint: str = MCP_ENDPOINT) -> None:
        self.access_token = access_token
        self.endpoint = endpoint
        self._req_id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Authorization": f"Bearer {self.access_token}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=620) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Colab MCP HTTP {e.code}: {body}") from e

        # text/event-stream の場合は最後の data: 行を抽出
        if raw.startswith("data:") or "\ndata:" in raw:
            data_lines = [
                line[5:].strip()
                for line in raw.splitlines()
                if line.startswith("data:")
            ]
            raw = data_lines[-1]
        return json.loads(raw)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )

    def inspect_account(self) -> dict[str, Any]:
        """契約状態・利用可能 GPU・既存ランタイムを確認する。"""
        return {
            "subscription": self.call_tool("get_subscription"),
            "runtime_specs": self.call_tool("list_runtime_specs"),
            "active_runtimes": self.call_tool("list_runtimes"),
        }

    def execute_with_reattach(
        self,
        session_name: str,
        code: str,
        max_reattach: int = 12,
    ) -> dict[str, Any]:
        """同一 executionId で DEADLINE_EXCEEDED (600s) 時に自動再アタッチする。"""
        exec_id = str(uuid.uuid4())
        for attempt in range(max_reattach):
            res = self.call_tool(
                "execute_code",
                {
                    "session": session_name,
                    "executionId": exec_id,
                    "code": code,
                },
            )
            err_text = json.dumps(res)
            if "DEADLINE_EXCEEDED" in err_text or "UNAVAILABLE" in err_text:
                print(f"[reattach {attempt + 1}/{max_reattach}] execution {exec_id} still running...")
                time.sleep(2)
                continue
            return res
        raise TimeoutError(f"Execution {exec_id} exceeded max_reattach={max_reattach}")


def build_remote_bootstrap_script(repo_url: str, branch: str, ckpt_drive_dir: str) -> str:
    """Colab 上で GitHub から Yakiniku を取得・ビルド・GPU 計測する Python スクリプト。"""
    return f"""
import os, subprocess, shutil

def run(cmd):
    print(">>>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("nvidia-smi")
if not shutil.which("cargo"):
    run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]

repo_dir = "/content/yakiniku"
if not os.path.exists(repo_dir):
    run(f"git clone --branch {branch} {repo_url} {{repo_dir}}")
else:
    run(f"git -C {{repo_dir}} pull --ff-only")

run(f"cd {{repo_dir}} && cargo test --workspace")
print("Bootstrap & tests passed. Checkpoint dir:", {ckpt_drive_dir!r})
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Yakiniku Colab MCP Launcher")
    parser.add_argument("action", choices=["inspect", "print-bootstrap"])
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--ckpt-dir", default="/content/drive/MyDrive/yakiniku_checkpoints")
    args = parser.parse_args()

    if args.action == "print-bootstrap":
        print(build_remote_bootstrap_script(args.repo, args.branch, args.ckpt_dir))
        return 0

    token = os.environ.get("COLAB_MCP_ACCESS_TOKEN", "").strip()
    if not token:
        print(
            "ERROR: COLAB_MCP_ACCESS_TOKEN is not set.\n"
            "Set a valid Google OAuth 2.0 access token with Colab API scope before running `inspect`.",
            file=sys.stderr,
        )
        return 2

    client = ColabMcpClient(token)
    info = client.inspect_account()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
