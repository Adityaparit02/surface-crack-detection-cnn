"""Surface crack detection -- shared code behind the training script and the app.

``crack_detection_cnn.py`` remains the training entry point. This package holds
the pieces the prediction CLI, the Streamlit app and the tests need:

* :mod:`crackdet.config` -- the constants, copied from the training script
* :mod:`crackdet.data_prep` -- dataset discovery and the 70/15/15 split
* :mod:`crackdet.labels` -- folder name to class index to verdict
* :mod:`crackdet.baseline` -- the classical placeholder predictor
* :mod:`crackdet.model` -- finding and loading a trained model

Design rule: **TensorFlow is imported inside the functions that need it, never
at module import time.** That keeps every module above importable, and the test
suite runnable, on a machine without TensorFlow installed.
"""

__version__ = "1.1.0"

__all__ = ["__version__"]
