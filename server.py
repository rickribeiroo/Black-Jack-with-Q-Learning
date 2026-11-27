"""HTTP server and JSON API for RL-Blackjack (Python standard library only)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from q_learning import RLBlackjackSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RLBlackjackHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a thread-safe RLBlackjackSession."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: Optional[RLBlackjackSession] = None,
    ) -> None:
        self.session = session or RLBlackjackSession()
        self.lock = threading.Lock()
        super().__init__(server_address, RLBlackjackHandler)


class RLBlackjackHandler(BaseHTTPRequestHandler):
    """Serves static HTML/CSS/JS assets and RL-Blackjack JSON endpoints."""

    server: RLBlackjackHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        # Keep console output clean unless debugging
        return

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Arquivo não encontrado."}, HTTPStatus.NOT_FOUND)
            return

        mime_type, _ = mimetypes.guess_type(str(file_path))
        content_type = mime_type or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript")):
            content_type = f"{content_type}; charset=utf-8"

        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Corpo JSON inválido.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Corpo JSON deve ser um objeto.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/state":
            with self.server.lock:
                snapshot = self.server.session.snapshot()
            self._send_json(snapshot)
            return

        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
            return

        # Serve static assets safely within STATIC_DIR
        rel_path = path.lstrip("/")
        candidate = (STATIC_DIR / rel_path).resolve()
        try:
            candidate.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json({"error": "Acesso negado."}, HTTPStatus.FORBIDDEN)
            return

        self._send_file(candidate)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            with self.server.lock:
                session = self.server.session
                if path == "/api/step":
                    snapshot = session.step()
                elif path == "/api/episode":
                    snapshot = session.run_episode()
                elif path == "/api/train":
                    episodes = int(body.get("episodes", 50))
                    snapshot = session.train(episodes)
                elif path == "/api/epochs":
                    num_epochs = int(body.get("epochs", 10))
                    episodes_per_epoch = int(body.get("episodes_per_epoch", 100))
                    session.run_epochs(num_epochs=num_epochs, episodes_per_epoch=episodes_per_epoch)
                    snapshot = session.snapshot()
                elif path == "/api/config":
                    alpha = float(body["alpha"])
                    gamma = float(body["gamma"])
                    epsilon = float(body["epsilon"])
                    snapshot = session.set_config(alpha=alpha, gamma=gamma, epsilon=epsilon)
                elif path == "/api/reset":
                    snapshot = session.reset()
                else:
                    self._send_json({"error": "Endpoint não encontrado."}, HTTPStatus.NOT_FOUND)
                    return

            self._send_json(snapshot)
        except (KeyError, TypeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    session: Optional[RLBlackjackSession] = None,
) -> RLBlackjackHTTPServer:
    """Create and return an RLBlackjackHTTPServer instance."""
    return RLBlackjackHTTPServer((host, port), session=session)


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor web RL-Blackjack (Q-Learning)")
    parser.add_argument("--host", default="127.0.0.1", help="Endereço de escuta (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Porta HTTP (padrão: 8000)")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"RL-Blackjack rodando em http://{args.host}:{args.port}")
    print("Pressione Ctrl+C para encerrar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando servidor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
