"""Compatibility bridges for extracted harness modules.

The refactor keeps module-level monkeypatch compatibility: legacy tests patch
names on ``longscope_twoagent`` (for example ``ta._post`` or
``ta.chat_with_reads``) and expect moved implementations to observe those
replacements. ``CallProxy`` objects exported by the new modules resolve
through the legacy module when it has an actual override, while avoiding
recursion through equivalent facade aliases.
"""
from __future__ import annotations

import functools
import sys


def legacy_module():
    return sys.modules.get("longscope_twoagent")


class CallProxy:
    """Late-bound callable that honours monkeypatches on a legacy module."""

    def __init__(self, name: str, impl, legacy_name: str = "longscope_twoagent"):
        self.name = name
        self.impl = impl
        self.legacy_name = legacy_name
        self.__name__ = getattr(impl, "__name__", name)
        self.__doc__ = getattr(impl, "__doc__", None)
        self.__qualname__ = getattr(impl, "__qualname__", name)
        self.__module__ = getattr(impl, "__module__", __name__)
        self.__wrapped__ = impl

    def resolve(self):
        legacy = sys.modules.get(self.legacy_name)
        if legacy is None:
            return self.impl
        cand = getattr(legacy, self.name, None)
        if cand is None:
            return self.impl
        # Direct alias or a compatibility facade of this same implementation.
        if cand is self or cand is self.impl:
            return self.impl
        if getattr(cand, "__harness_impl__", None) is self:
            return self.impl
        return cand

    def __call__(self, *args, **kwargs):
        return self.resolve()(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self.resolve(), item)


class ExternalProxy:
    """Late-bound callable whose implementation lives in another module.

    Resolution always goes through the legacy ``longscope_twoagent`` module
    attribute when present, so monkeypatches applied there take effect.
    ``module``/``attr`` can provide a fallback lookup chain.
    """

    def __init__(self, name: str, *, fallback=None):
        self.name = name
        self.fallback = fallback
        self.__name__ = name
        self.__doc__ = getattr(fallback, "__doc__", None)
        self.__qualname__ = name

    def resolve(self):
        legacy = legacy_module()
        if legacy is not None and hasattr(legacy, self.name):
            return getattr(legacy, self.name)
        if self.fallback is not None:
            return self.fallback
        raise AttributeError(self.name)

    def __call__(self, *args, **kwargs):
        return self.resolve()(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self.resolve(), item)


def legacy_value(name: str, default):
    """Read a module-level constant, preferring a monkeypatched legacy value."""
    legacy = legacy_module()
    if legacy is not None and hasattr(legacy, name):
        return getattr(legacy, name)
    return default


def legacy_callable(name: str, default):
    """Resolve a callable/class name through the legacy module override."""
    legacy = legacy_module()
    if legacy is None:
        return default
    cand = getattr(legacy, name, None)
    if cand is None:
        return default
    if cand is default:
        return default
    if getattr(cand, "__harness_impl__", None) is default:
        return default
    return cand


def is_original(name: str) -> bool:
    """True while a legacy module attribute has not been monkeypatched.

    Facade wrappers/proxies are marked with ``__harness_impl__`` (or are
    CallProxy instances); test replacements are plain functions/classes.
    Mirrors the old identity sentinels (``_post is _RAW_POST``,
    ``_pytest_file is _DEFAULT_PYTEST_FILE``).
    """
    legacy = legacy_module()
    if legacy is None:
        return True
    cand = getattr(legacy, name, None)
    if cand is None:
        return True
    if isinstance(cand, (CallProxy, ExternalProxy)):
        return True
    return hasattr(cand, "__harness_impl__")


def proxy_namespace(names, namespace: dict) -> dict:
    """Return a namespace with each named callable wrapped in a CallProxy."""
    out = dict(namespace)
    for name in names:
        impl = out.get(name)
        if callable(impl) and not isinstance(impl, (CallProxy, ExternalProxy)):
            out[name] = CallProxy(name, impl)
    return out
