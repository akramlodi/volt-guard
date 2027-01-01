"""Starts and stops the local Mosquitto broker with Docker Compose."""
import json
import os
import shutil
import subprocess
from pathlib import Path

from .config import ROOT, load

COMPOSE_FILE = ROOT / "deploy" / "docker-compose.yml"
COLIMA_SOCKET = Path.home() / ".colima" / "voltguard" / "docker.sock"


def docker_env() -> dict:
    """Environment for docker commands. Never changes the user's Docker settings.

    Prefers DOCKER_HOST, then the 'voltguard' Colima profile, then the current
    context. If ~/.docker/config.json names a credential helper that is not
    installed, an empty config is used, because the image is public.
    """
    env = dict(os.environ)
    if "DOCKER_HOST" not in env and "DOCKER_CONTEXT" not in env and COLIMA_SOCKET.exists():
        env["DOCKER_HOST"] = f"unix://{COLIMA_SOCKET}"
    if "DOCKER_HOST" in env and "DOCKER_CONFIG" not in env:
        try:
            helper = json.loads((Path.home() / ".docker" / "config.json").read_text()).get("credsStore")
        except (OSError, ValueError):
            helper = None
        if helper and not shutil.which(f"docker-credential-{helper}"):
            empty = ROOT / "artifacts" / "docker-config"
            empty.mkdir(parents=True, exist_ok=True)
            env["DOCKER_CONFIG"] = str(empty)
    return env


def compose_command():
    """['docker', 'compose'] or ['docker-compose'], or None if neither works."""
    for cmd in (["docker", "compose"], ["docker-compose"]):
        if shutil.which(cmd[0]) and subprocess.run([*cmd, "version"], env=docker_env(), capture_output=True).returncode == 0:
            return cmd
    return None


def available() -> bool:
    """True if a Docker daemon answers and Compose is installed."""
    if not shutil.which("docker"):
        return False
    try:
        up = subprocess.run(["docker", "info"], env=docker_env(), capture_output=True, timeout=15).returncode == 0
    except subprocess.TimeoutExpired:
        return False
    return up and compose_command() is not None


class Broker:
    """A Compose project. Tests use their own project name and port."""

    def __init__(self, project="voltguard", port=None):
        self.port = port or load("mqtt")["port"]
        self.cmd = [*(compose_command() or ["docker", "compose"]), "-p", project, "-f", str(COMPOSE_FILE)]
        self.env = docker_env() | {"VOLTGUARD_MQTT_PORT": str(self.port)}

    def _run(self, *args):
        r = subprocess.run([*self.cmd, *args], env=self.env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"docker compose {' '.join(args)} failed:\n{r.stderr.strip()}")
        return r.stdout

    def up(self):
        self._run("up", "-d", "--wait")

    def stop(self):
        """Stop the container. Broker data is kept."""
        self._run("stop")

    def down(self, delete_data=False):
        self._run("down", *(["--volumes"] if delete_data else []))

    def version(self) -> str:
        return self._run("exec", "-T", "mosquitto", "sh", "-c", "mosquitto -h | head -1").strip()


def main(action: str) -> None:
    if not available():
        raise SystemExit("Docker is not running or Compose is missing. See docs/mqtt.md.")
    b = Broker()
    if action == "up":
        b.up()
        print(f"broker ready on 127.0.0.1:{b.port}")
    else:
        b.down()
        print("broker stopped; its queued messages are kept")
