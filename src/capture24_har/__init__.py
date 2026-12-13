"""Activity-intensity recognition on the CAPTURE-24 wrist accelerometer dataset.

A small, documented pipeline: load -> quality control -> windowing ->
hand-crafted features -> random forest (+ HMM smoothing) -> participant-grouped
evaluation. Method choices follow the OxWearables capture24 benchmark
(https://github.com/OxWearables/capture24) and Chan et al. (2024), Sci Data 11, 1135.
"""

__version__ = "0.1.0"
