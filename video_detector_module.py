"""
video_detector_module.py
Thin re-export of VideoDeepfakeDetector so 05_train_dataset.py can import it
without conflicting with the standalone 04_video_detector.py entry point.
"""
from importlib.util import spec_from_file_location, module_from_spec
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_spec = spec_from_file_location("_04_video_detector",
                                os.path.join(_here, "04_video_detector.py"))
_mod  = module_from_spec(_spec)
_spec.loader.exec_module(_mod)

VideoDeepfakeDetector = _mod.VideoDeepfakeDetector

__all__ = ["VideoDeepfakeDetector"]

