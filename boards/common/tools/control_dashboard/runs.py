"""Runs of saved tests: whether a test can run, starting run_test.py, its state, stopping it.

One run at a time (the boards are shared). A run is a process of its own (run_test.py, in a
session of its own: stopping the dashboard does not stop it); its folder <data>/runs/<id> holds
state.json, which run_test.py writes and this module reads, and run.log, its output.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import store
from resources import ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_test.py")
sys.path.insert(0, HERE)
import run_test  # noqa: E402  (find_case, recipe_training, busy_processes)

FINAL = ("done", "built", "host done", "failed", "stopped", "lost")


def pid_runs_runner(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            return b"run_test.py" in handle.read()
    except OSError:
        return False


def tail(path: str, lines: int) -> list[str]:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


class Runs:
    def __init__(self, data: str, host_build: str) -> None:
        self.folder = os.path.join(data, "runs")
        self.data = data
        self.host_build = host_build
        os.makedirs(self.folder, exist_ok=True)
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.case_cache: dict[str, str | None] = {}

    # --- Runs ---------------------------------------------------------------------------------

    def state(self, run_id: str) -> dict:
        if not store.NAME.match(f"{run_id}.json") or run_id == "builds":
            raise store.StoreError(f"not a run: {run_id!r}")
        folder = os.path.join(self.folder, run_id)
        try:
            with open(os.path.join(folder, "state.json"), encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError) as error:
            if os.path.isdir(folder):  # started, state not written yet
                return {"id": run_id, "phase": "starting", "message": "", "nodes": [], "work": folder}
            raise store.StoreError(f"there is no run {run_id}") from error
        if state.get("phase") not in FINAL and not pid_runs_runner(state.get("pid")):
            state["phase"], state["message"] = "lost", "the run's process ended without finishing its state (killed?)"
        return state

    def active(self) -> str | None:
        """The run that is running now, if any (also one started by an earlier dashboard)."""
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return os.path.basename(self.process.args[self.process.args.index("--run-dir") + 1])
        for run_id in self.ids()[:5]:
            state = self.state(run_id)
            if state.get("phase") not in FINAL and pid_runs_runner(state.get("pid")):
                return run_id
        return None

    def ids(self) -> list[str]:
        names = [name for name in os.listdir(self.folder) if name != "builds" and os.path.isdir(os.path.join(self.folder, name))]
        return sorted(names, reverse=True)

    def list(self, limit: int = 20) -> list[dict]:
        out = []
        for run_id in self.ids()[:limit]:
            try:
                state = self.state(run_id)
            except store.StoreError:
                continue
            out.append({"id": run_id, "test": (state.get("test") or {}).get("name"), "phase": state.get("phase"), "pass": state.get("pass"),
                        "build_only": state.get("build_only"), "started": state.get("started"), "finished": state.get("finished"),
                        "error": state.get("error"), "boards": [node.get("board") for node in state.get("nodes", [])]})
        return out

    def get(self, run_id: str, lines: int = 80) -> dict:
        state = self.state(run_id)
        state["log"] = tail(os.path.join(self.folder, run_id, "run.log"), lines)
        state["folder"] = os.path.relpath(os.path.join(self.folder, run_id), ROOT)
        return state

    def start(self, test_path: str, test: dict, options: dict) -> str:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise store.StoreError("a run is running: one at a time (the boards are shared)")
        if self.active():
            raise store.StoreError("a run is running: one at a time (the boards are shared)")
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{store.slug(test['name'])[:40]}"
        folder = os.path.join(self.folder, run_id)
        os.makedirs(folder, exist_ok=True)
        command = [sys.executable, RUNNER, "--test", test_path, "--run-dir", folder, "--data", self.data, "--host-build", self.host_build,
                   "--lab", options["lab"], "--board-timeout", str(int(options.get("board_timeout") or 1200))]
        for key in ("subnet", "gateway"):
            if options.get(key):
                command += [f"--{key}", str(options[key])]
        if options.get("build_only", True):
            command.append("--build-only")
        if options.get("keep"):
            command.append("--keep")
        if options.get("no_address_check"):
            command.append("--no-address-check")
        log = open(os.path.join(folder, "run.log"), "wb")  # noqa: SIM115  (the child writes it; closed below)
        try:
            with self.lock:
                self.process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1"))
        finally:
            log.close()
        return run_id

    def stop(self, run_id: str) -> dict:
        state = self.state(run_id)
        pid = state.get("pid")
        if state.get("phase") in FINAL or not pid_runs_runner(pid):
            raise store.StoreError(f"the run {run_id} is not running")
        os.kill(pid, signal.SIGTERM)
        return {"stopping": run_id, "note": "the boards that got a node get their default firmware back first"}

    # --- Whether a test can run ---------------------------------------------------------------

    def case_of(self, model_id: str, files: tuple[str, str]) -> str | None:
        if model_id not in self.case_cache:
            self.case_cache[model_id] = run_test.find_case(*files)
        return self.case_cache[model_id]

    def readiness(self, test: dict | None, check: dict, files: tuple[str, str] | None, lab_files: dict[str, list[str]], entries: dict[str, dict]) -> dict:
        """What stands in the way of building (``build``) and of running on the boards (``boards``), and what the run needs to know."""
        build, boards, notes = [], [], []
        out: dict = {"build": build, "boards": boards, "notes": notes, "case": None, "recipe": None, "lab_files": [], "busy": [], "active": self.active()}
        if test is None:
            build.append("Save the test first: a run reads the saved file.")
        if check.get("errors"):
            build.append(f"The checks found {check['errors']} error(s).")
        model_id = ((test or {}).get("model") or {}).get("id")
        if files and model_id:
            case = self.case_of(model_id, files)
            if case is None:
                build.append("The model has no data set and recipe: a run needs a train_compare case (a model of build/cluster_tests*/<scenario>/case, "
                             "or one written by examples/train_compare/export_case.py).")
            else:
                out["case"] = os.path.relpath(case, ROOT)
                recipe = run_test.recipe_training(case)
                out["recipe"] = recipe
                trains = {key: (test or {}).get("training", {}).get(key) for key in recipe}
                if trains != recipe:
                    build.append(f"A run trains as the case's recipe says ({recipe['mode']}, {recipe['optimizer']}"
                                 f"{', BPTT ' + str(recipe['bptt_window']) if recipe['bptt_window'] else ''}): set the training of the test to it.")
        names = [node.get("board") for node in (test or {}).get("nodes", [])]
        if test and test.get("scope") == "single" and names and names[0] in entries:
            method = entries[names[0]].get("flash")
            if method not in run_test.ct.CMAKE_METHODS:
                build.append(f"{names[0]}: a test on one ESP board is not run in this version (its console resets the chip when it is opened).")
        candidates = [path for path, boards_in in lab_files.items() if names and all(name in boards_in for name in names)]
        out["lab_files"] = sorted(candidates, key=lambda path: len(lab_files[path]))
        if names and not candidates:
            build.append("No lab file holds all boards of the test.")
        if out["active"]:
            build.append(f"The run {out['active']} is running.")
        out["busy"] = run_test.busy_processes([entries[name] for name in names if name in entries], list(entries.values()))
        if out["busy"]:
            boards.append("The boards of this test are in use by another program now (another test, a flash, a console): " + ", ".join(out["busy"][:6]))
        for name in names:
            entry = entries.get(name, {})
            if entry.get("flash") == "n6-load":
                notes.append(f"{name}: the NUCLEO-N657X0-Q runs its node from RAM: development boot first (BOOT1 on 2-3, RESET); "
                             "afterwards its own firmware starts again only in flash boot (BOOT1 back to 1-2, RESET).")
            if entry.get("flash") == "pi" and entry.get("ip") == "auto":
                notes.append(f"{name}: its address is asked over SSH.")
            if entry.get("flash") in run_test.ct.ESP_METHODS:
                notes.append(f"{name}: flashed over USB ({entry.get('console', 'no console')}).")
            if entry.get("flash") == "bouffalo":
                notes.append(f"{name}: flashed through its boot ROM over its own USB (tools/flash.py, no key); alone it is built without WLAN, "
                             "so that its console keeps the whole log until it is read. A cluster with it and its static address have not run yet.")
        out["can_build"] = not build
        out["can_run"] = not build and not boards
        return out
