#!/usr/bin/env python3
import argparse
import socket
import subprocess
import sys
from shutil import which


def guess_lan_ip() -> str:
    # Doesn’t actually send packets; just asks the OS what route it would use.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description="Start MLX-Audio API server for LAN use.")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    ap.add_argument("--workers", type=int, default=1, help="Pass --workers to mlx_audio.server")
    ap.add_argument("--verbose", action="store_true", help="Pass --verbose to mlx_audio.server")
    args = ap.parse_args()

    if which("mlx_audio.server") is None:
        print("Couldn't find 'mlx_audio.server' on PATH. Is mlx-audio installed in this env?", file=sys.stderr)
        sys.exit(1)

    lan_ip = guess_lan_ip()
    print(f"\nMLX-Audio server will be reachable (from your LAN) at:")
    print(f"  http://{lan_ip}:{args.port}\n")
    print("Starting server… (Ctrl+C to stop)\n")

    cmd = ["mlx_audio.server", "--host", args.host, "--port", str(args.port), "--workers", str(args.workers)]
    if args.verbose:
        cmd.append("--verbose")

    # Let mlx_audio.server own the terminal.
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
