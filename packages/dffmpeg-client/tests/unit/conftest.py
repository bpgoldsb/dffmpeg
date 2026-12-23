import os

import pytest


def pytest_collection_modifyitems(items):
    conftest_dir = os.path.dirname(__file__)
    for item in items:
        if str(item.fspath).startswith(conftest_dir):
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _proxy_stdin_not_a_pipe(monkeypatch):
    """
    The proxy forwards job_control bytes when its fd 0 is a pipe. Under a test
    runner fd 0 may be anything (a pipe in CI), so point the proxy at an
    invalid fd by default; stdin tests override it with an os.pipe().
    """
    from dffmpeg.client import cli

    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", -1)
