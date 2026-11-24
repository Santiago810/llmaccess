"""Local configuration initialization, alias discovery, and resolved model settings."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

import yaml

from . import __version__
from .config import list_aliases, load_model_config
from .config_store import default_config_text, resolve_config_path
from .exceptions import ModelConfigError


def _initialize(path: Path) -> None:
    template = default_config_text()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as output:
        output.write(template)


def _display_settings(value, *, show_secrets: bool = False):
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            normalized = name.lower().replace('-', '_')
            if normalized == 'api_key' or normalized.endswith('_api_key'):
                continue
            sensitive = normalized in {
                'authorization', 'proxy_authorization', 'password',
                'token', 'secret', 'client_secret',
            } or normalized.endswith(('_token', '_secret', '_password'))
            result[name] = '***' if sensitive and item and not show_secrets else _display_settings(
                item, show_secrets=show_secrets,
            )
        return result
    if isinstance(value, list):
        return [_display_settings(item, show_secrets=show_secrets) for item in value]
    return value


def _list_models(config_path, *, show_secrets: bool = False) -> int:
    models = {}
    status = 0
    for alias in list_aliases(config_path=config_path):
        try:
            # API keys are omitted from listings, so do not resolve or validate them.
            settings = asdict(load_model_config(
                alias, config_path=config_path, overrides={'api_key': None},
            ))
            settings.pop('alias')
            models[alias] = _display_settings(settings, show_secrets=show_secrets)
        except ModelConfigError as error:
            models[alias] = {'error': str(error)}
            print(f'Configuration error for model alias {alias!r}: {error}', file=sys.stderr)
            status = 1
    print(yaml.safe_dump({'models': models}, allow_unicode=True, sort_keys=False), end='')
    return status


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run local configuration commands, omitting API keys from model listings."""
    parser = argparse.ArgumentParser(prog='llmaccess', description=__doc__)
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    commands = parser.add_subparsers(dest='command')
    for name, help_text in (
        ('init', 'Create a configuration template without overwriting existing files'),
        ('aliases', 'List configured model aliases without showing credentials'),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--config', metavar='PATH', help='Use a custom configuration path')
    model = commands.add_parser('model', help='Inspect resolved model configurations')
    model_commands = model.add_subparsers(dest='model_command', required=True)
    model_list = model_commands.add_parser('list', help='Show all models with merged environment settings')
    model_list.add_argument('--config', metavar='PATH', help='Use a custom configuration path')
    model_list.add_argument('--show-secrets', action='store_true', help='Display other credentials without redaction; API keys are always omitted')
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0
    try:
        if arguments.command == 'init':
            path, _ = resolve_config_path(arguments.config)
            _initialize(path)
            print(f'Created {path}')
            print('Edit model and api_base in this file.')
            print('Set LLM_API_KEY in your project .env, then run from that directory: llmaccess aliases')
        elif arguments.command == 'model':
            return _list_models(arguments.config, show_secrets=arguments.show_secrets)
        else:
            for alias in list_aliases(config_path=arguments.config):
                print(alias)
    except FileExistsError:
        print('Configuration already exists; refusing to overwrite it.', file=sys.stderr)
        return 1
    except ModelConfigError as error:
        print(f'Configuration error: {error}', file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print('Cannot access the configuration path; check its permissions.', file=sys.stderr)
        return 1
    return 0
