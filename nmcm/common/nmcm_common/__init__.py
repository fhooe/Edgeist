"""Code shared by the NMCM tools.

- :mod:`nmcm_common.ir`, :mod:`nmcm_common.executor`, :mod:`nmcm_common.passes`,
  :mod:`nmcm_common.nmcf` and :mod:`nmcm_common.export` need numpy only.
- :mod:`nmcm_common.frontends` builds the model representation from PyTorch;
  its ``torch_*`` modules import ``torch`` when they are used.
- :mod:`nmcm_common.nn` contains PyTorch example models and imports ``torch``.

Importing ``nmcm_common`` itself never imports ``torch``.
"""
