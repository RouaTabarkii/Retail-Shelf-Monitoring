"""Simule ultralytics s'il n'est pas installé (CI sans torch ni poids)."""

import importlib.util
import sys
import types

if importlib.util.find_spec("ultralytics") is None:
    stub = types.ModuleType("ultralytics")
    stub.YOLO = object
    sys.modules["ultralytics"] = stub
