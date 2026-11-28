"""Validate process routing without launching W&B jobs or requiring GPUs."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_wandb(tmp_path):
    command = tmp_path / "wandb"
    command.write_text(
        '#!/bin/sh\n'
        'printf "%s|%s\\n" "$CUDA_VISIBLE_DEVICES" "$*" >> "$SWEEP_TEST_LOG"\n'
        'exit "${SWEEP_TEST_EXIT:-0}"\n'
    )
    command.chmod(0o755)
    log = tmp_path / "calls"
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
           "SWEEP_TEST_LOG": str(log)}
    return env, log


def test_one_agent_per_selected_gpu(fake_wandb):
    env, log = fake_wandb
    env["CUDA_DEVICES"] = "2,5"
    subprocess.run(["bash", str(ROOT / "run_sweeps.sh"), "team/project/id"], env=env, check=True)
    assert sorted(log.read_text().splitlines()) == [
        "2|agent team/project/id", "5|agent team/project/id",
    ]


def test_cpu_agent_and_failure_propagation(fake_wandb):
    env, log = fake_wandb
    env.update(CUDA_DEVICES="cpu", SWEEP_TEST_EXIT="7")
    result = subprocess.run(["bash", str(ROOT / "run_sweeps.sh"), "team/project/id"], env=env)
    assert result.returncode == 1
    assert log.read_text().splitlines() == ["|agent team/project/id"]


@pytest.mark.parametrize("args", [[], ["bare-id"], ["team/project/id", "extra"]])
def test_invalid_arguments_do_not_start_jobs(fake_wandb, args):
    env, log = fake_wandb
    result = subprocess.run(["bash", str(ROOT / "run_sweeps.sh"), *args], env=env, capture_output=True)
    assert result.returncode == 2
    assert not log.exists()
