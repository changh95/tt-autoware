# SPDX-License-Identifier: Apache-2.0
"""METEOR 2 (TIER IV, AutowareFoundation/meteor2 v1.0) on a Tenstorrent Blackhole p150 (tt-nn), packaged as
changh95/METEOR-2-p150 (both released forms: ``gather`` and ``npu``).

    from tt_meteor2 import METEOR2, load_sample

    with METEOR2.from_pretrained(variant="gather") as model:
        out = model(**load_sample("code/tt_meteor2/samples/synthetic_8cam.json"))

Importing the package has no side effects (no device, no ttnn / torch import, no network). The HTTP server is
``tt_meteor2.server.app:app``. ``tt_meteor2.ttaw`` is the vendored shared package of the Autoware ports (copied
unchanged from changh95/meteor-p150; ``ttaw/VENDORED.json`` records its version and file hashes; never edit it here).
"""

__version__ = "0.1.0"
__all__ = ["METEOR2", "Output", "open_device", "load_image", "load_sample", "__version__"]

_LAZY = {
    "METEOR2": (".api", "METEOR2"),
    "Output": (".api", "Output"),
    "open_device": (".device", "open_device"),
    "load_image": (".io", "load_image"),
    "load_sample": (".api", "load_sample"),
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__)
