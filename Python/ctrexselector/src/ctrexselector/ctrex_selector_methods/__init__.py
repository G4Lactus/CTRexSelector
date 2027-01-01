"""Complex T-Rex selectors, one subpackage per dummy mechanism.

``ad`` holds the augmented-dummy selectors (classical, GVS, DA), which the
package root exports as well.
"""

from __future__ import annotations

from . import ad

__all__ = ["ad"]
