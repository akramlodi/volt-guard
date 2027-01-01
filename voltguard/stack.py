"""Starts and stops the local Mosquitto, PostgreSQL and Prometheus containers with Docker Compose."""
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
    installed, an empty config is used, because the images are public.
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


class Stack:
    """The Compose project. Tests use their own project name and ports."""

    def __init__(self, project="voltguard", mqtt_port=None, pg_port=None, prometheus_port=None, prometheus_config=None):
        self.mqtt_port = mqtt_port or load("mqtt")["port"]
        self.pg_port = pg_port or load("cloud")["port"]
        self.prometheus_port = prometheus_port or load("metrics")["prometheus"]["port"]
        self.cmd = [*(compose_command() or ["docker", "compose"]), "-p", project, "-f", str(COMPOSE_FILE)]
        self.env = docker_env() | {"VOLTGUARD_MQTT_PORT": str(self.mqtt_port), "VOLTGUARD_PG_PORT": str(self.pg_port),
                                   "VOLTGUARD_PROMETHEUS_PORT": str(self.prometheus_port)}
        if prometheus_config:
            self.env["VOLTGUARD_PROMETHEUS_CONFIG"] = str(prometheus_config)

    def _run(self, *args):
        return self._check([*self.cmd, *args])

    def docker(self, *args) -> str:
        return self._check(["docker", *args])

    def _check(self, cmd):
        r = subprocess.run(cmd, env=self.env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr.strip()}")
        return r.stdout.strip()

    def up(self, *services):
        """Start services and wait until they are healthy."""
        self._run("up", "-d", "--wait", *services)
        if not services or "mosquitto" in services:
            from .consumer import register
            register(self.mqtt_port)         # so events queue even before the consumer's first run

    def stop(self, service):
        """Stop a container. Its data is kept."""
        self._run("stop", service)

    def container(self, service) -> str:
        return self._run("ps", "-a", "-q", service)

    def remove(self, service):
        """Remove a container. Its data is kept."""
        self._run("rm", "--stop", "--force", service)

    def destroy(self):
        """Remove every container and volume of this project. Only for test projects."""
        self._run("down", "--volumes")

    def broker_version(self) -> str:
        return self._run("exec", "-T", "mosquitto", "sh", "-c", "mosquitto -h | head -1")

    def memory(self, service) -> dict:
        used, limit = self.docker("stats", "--no-stream", "--format", "{{.MemUsage}}", self.container(service)).split(" / ")
        return {"in_use": used, "container_limit": limit, "docker_vm_total_mib": int(self.docker("info", "--format", "{{.MemTotal}}")) // 2 ** 20}


def main(service: str, action: str) -> None:
    if not available():
        raise SystemExit("Docker is not running or Compose is missing. See docs/mqtt.md.")
    s, name = Stack(), {"broker": "mosquitto", "postgres": "postgres", "prometheus": "prometheus"}[service]
    port = {"broker": s.mqtt_port, "postgres": s.pg_port, "prometheus": s.prometheus_port}[service]
    if action == "up":
        s.up(name)
        print(f"{service} ready on 127.0.0.1:{port}")
    else:
        s.remove(name)
        print(f"{service} stopped; its data is kept")
