"""Keep offline tests independent of user configuration and credentials."""

import os
import socket

import pytest

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')


@pytest.fixture(autouse=True)
def isolated_user_configuration(monkeypatch, tmp_path, request):
    if request.node.get_closest_marker('integration'):
        return
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('LLMACCESS_CONFIG', raising=False)
    monkeypatch.setattr(socket.socket, 'connect', _block_network)
    monkeypatch.setattr(socket.socket, 'connect_ex', _block_network)


def _block_network(*args, **kwargs):
    raise AssertionError('network connections are forbidden in offline tests')
