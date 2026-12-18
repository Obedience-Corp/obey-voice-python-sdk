"""Started by the engine as an MCP server. Relays its stdio to the SDK process.

Runs as a plain script in isolated mode, so it uses only the standard library
and imports nothing from the package.
"""

import os
import socket
import sys
import threading


def main() -> None:
    port = int(os.environ["OBEY_VOICE_SDK_PORT"])
    link = socket.create_connection(("127.0.0.1", port))
    link.sendall(os.environ["OBEY_VOICE_SDK_SECRET"].encode() + b"\n")

    def upstream() -> None:
        for line in sys.stdin.buffer:
            link.sendall(line)
        link.shutdown(socket.SHUT_WR)

    threading.Thread(target=upstream, daemon=True).start()
    for line in link.makefile("rb"):
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
