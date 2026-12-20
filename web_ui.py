import os
import threading
import time
import webbrowser

# Ensure local loopback checks bypass any active VPN or system proxy
for _proxy_key in ("NO_PROXY", "no_proxy"):
    _existing = os.environ.get(_proxy_key, "")
    _hosts = [h.strip() for h in _existing.split(",") if h.strip()]
    for _local_host in ("localhost", "127.0.0.1", "0.0.0.0"):
        if _local_host not in _hosts:
            _hosts.append(_local_host)
    os.environ[_proxy_key] = ",".join(_hosts)

import uvicorn

from api_server import app  # noqa: F401
from app_state import check_windows_gpu_warnings


def _open_browser_delayed(url: str, delay: float = 1.2):
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    for _gpu_warn in check_windows_gpu_warnings():
        print(_gpu_warn)

    print("Starting Chatterbox Audiobook Studio at http://127.0.0.1:7860")
    threading.Thread(target=_open_browser_delayed, args=("http://127.0.0.1:7860",), daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="warning")
