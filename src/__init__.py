"""Package initializer for the LungCancer_XRay src package.

This module imports public names from all non-private submodules so that
common base classes and helpers can be imported directly from the package
root.

Example:
    from src import SomeModel
"""

import importlib
import pkgutil
from pathlib import Path

__all__ = []

_package_dir = Path(__file__).resolve().parent
for _finder, module_name, _ispkg in pkgutil.iter_modules([str(_package_dir)]):
    if module_name.startswith("_"):
        continue
    module = importlib.import_module(f"{__name__}.{module_name}")
    for attribute_name in dir(module):
        if attribute_name.startswith("_"):
            continue
        attribute_value = getattr(module, attribute_name)
        if attribute_name not in globals():
            globals()[attribute_name] = attribute_value
        if attribute_name not in __all__:
            __all__.append(attribute_name)
