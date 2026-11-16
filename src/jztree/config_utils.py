"""Config dataclasses with explicit dynamic fields and readable output."""
from dataclasses import dataclass, fields, is_dataclass
import inspect
import json
import sys
from pathlib import Path
import re
import subprocess
from typing import Literal, dataclass_transform, get_args, get_origin, get_type_hints
from urllib.parse import quote

import jax


def _source_link(cls, local=False):
    try:
        source = Path(inspect.getsourcefile(cls)).resolve()
        line = inspect.getsourcelines(cls)[1]
        if local:
            return source.as_uri() + f"#L{line}"
        def git(*args):
            return subprocess.check_output(
                ['git', '-C', str(source.parent), *args], text=True,
                stderr=subprocess.DEVNULL, timeout=1).strip()
        root = Path(git('rev-parse', '--show-toplevel'))
        path = source.relative_to(root).as_posix()
        # Local edits can shift class definitions relative to the committed source.
        if git('status', '--porcelain', '--', path):
            return None
        remote = git('remote', 'get-url', 'origin')
        match = re.fullmatch(r'(?:https://github.com/|git@github.com:)([^/]+/[^/]+?)(?:\.git)?', remote)
        if match:
            return f'https://github.com/{match[1]}/blob/{git("rev-parse", "HEAD")}/{quote(path)}#L{line}'
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        pass
    # Wheels have no checkout; use provenance recorded by the native build.
    try:
        package = cls.__module__.split('.')[0]
        package_dir = Path(sys.modules[package].__file__).resolve().parent
        metadata = json.loads((package_dir / '_source.json').read_text())
        path = source.relative_to(package_dir).as_posix()
        repo, revision = metadata['repository'], metadata['revision']
        if re.fullmatch(r'[\w.-]+/[\w.-]+', repo) and re.fullmatch(r'[0-9a-f]{40}', revision):
            return f'https://github.com/{repo}/blob/{revision}/src/{package}/{quote(path)}#L{line}'
    except (OSError, ValueError, KeyError, TypeError, UnboundLocalError):
        pass
    return None


def _config_repr(config):
    lines = [type(config).__name__]
    try:
        hints = get_type_hints(type(config))
    except (NameError, TypeError):
        hints = {}
    for f in fields(config):
        if not f.repr:
            continue
        value = getattr(config, f.name)
        text = _config_repr(value) if is_dataclass(value) and not isinstance(value, type) else repr(value)
        first, *rest = text.splitlines()
        annotation = hints.get(f.name, f.type)
        options = get_args(annotation)
        hint = ': ' + ' | '.join(repr(x) for x in options) if get_origin(annotation) is Literal else ''
        lines.append(f'    {f.name}{hint} = {first}')
        lines.extend('    ' + line for line in rest)
    return '\n'.join(lines)


def _rich_text(config, links='github'):
    from rich.highlighter import ReprHighlighter
    from rich.style import Style
    text = ReprHighlighter()(_config_repr(config))
    def visit(obj):
        link = _source_link(type(obj), local=links == 'local') if links else None
        if link:
            text.highlight_words([type(obj).__name__], Style(link=link))
        for f in fields(obj):
            value = getattr(obj, f.name)
            if is_dataclass(value) and not isinstance(value, type):
                visit(value)
    visit(config)
    return text


def _print(config, *, file=None, links='github'):
    """Print a config; links may be 'github', 'local', or None. No network access."""
    if links not in ('github', 'local', None):
        raise ValueError("links must be 'github', 'local', or None")
    try:
        from rich.console import Console
    except ImportError:
        print(repr(config), file=file)
    else:
        Console(file=file).print(_rich_text(config, links))


def _rich_console(config, console, options):
    yield _rich_text(config)


def _mimebundle(config, include=None, exclude=None):
    try:
        from rich.jupyter import JupyterMixin
        return JupyterMixin._repr_mimebundle_(_rich_text(config), include, exclude)
    except ImportError:
        return {'text/plain': repr(config)}


@dataclass_transform()
def config_dataclass(*, data_fields=(), **kwargs):
    """Register explicitly dynamic fields; all remaining fields are static metadata.

    Subclasses must also use this decorator and list their dynamic fields.
    Rich is optional; ordinary repr always returns plain text.
    """
    def decorate(cls):
        cls = dataclass(**kwargs)(cls)
        names = {f.name for f in fields(cls)}
        if set(data_fields) - names:
            raise ValueError(f'Unknown dynamic fields: {set(data_fields) - names}')
        jax.tree_util.register_dataclass(
            cls, data_fields=list(data_fields),
            meta_fields=[f.name for f in fields(cls) if f.name not in data_fields])
        cls.__repr__ = _config_repr
        cls.print = _print
        cls.__rich_console__ = _rich_console
        cls._repr_mimebundle_ = _mimebundle
        return cls
    return decorate
