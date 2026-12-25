"""RideSense 根目录快捷启动入口。

用法:
    python server.py
等价于:
    python members/m6_deploy/server.py
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from members.m6_deploy.server import (  # noqa: E402
    MOCK_MODE,
    MODELS,
    MODEL_META,
    SERVER_HOST,
    SERVER_PORT,
    app,
    print_startup_banner,
    run_server,
)

__all__ = [
    "app",
    "SERVER_HOST",
    "SERVER_PORT",
    "MOCK_MODE",
    "MODELS",
    "MODEL_META",
    "print_startup_banner",
    "run_server",
]

if __name__ == "__main__":
    run_server()
