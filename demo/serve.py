"""Serve the demo on http :8000 and https :8443 from ONE process (one ModelWorker, one NPU memory budget).
Run: python -m demo.serve   (cwd /zoo-src). The https port exists because browsers allow the webcam only there."""
import asyncio
import logging
import os
import subprocess

import uvicorn

from demo.app import app

log = logging.getLogger("demo.serve")
CERT_DIR = os.environ.get("ZOO_CERTS", "/certs")


def make_cert():
    key, crt = os.path.join(CERT_DIR, "demo.key"), os.path.join(CERT_DIR, "demo.crt")
    if not (os.path.isfile(key) and os.path.isfile(crt)):
        os.makedirs(CERT_DIR, exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-subj", "/CN=npu-zoo", "-keyout", key, "-out", crt], check=True)
    return key, crt


async def main():
    servers = [uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000))]
    try:
        key, crt = make_cert()
        servers.append(uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8443,
                                                     ssl_keyfile=key, ssl_certfile=crt)))
    except Exception as e:
        logging.basicConfig(level=logging.INFO)
        log.warning("no https (certificate failed: %s), serving http only", e)
    await asyncio.gather(*(s.serve() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
