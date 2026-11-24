# Common

This module contains code shared across multiple python applications.

| Package | Content | Needs |
| --- | --- | --- |
| `nmcm_common.ir` | framework-neutral model graph, graph files (`.npz`) | numpy |
| `nmcm_common.executor` | numpy reference executor and int8 simulation | numpy |
| `nmcm_common.passes` | BatchNorm folding, activation fusion, recurrent splitting, quantisation calibration | numpy |
| `nmcm_common.nmcf` | NMCF layout tables (layout 2 and 3), binary writer, reader | numpy |
| `nmcm_common.export` | the export pipeline | numpy |
| `nmcm_common.frontends` | builds the graph from PyTorch (`torch_fx`, `torch_hooks`) | torch, when used |
| `nmcm_common.utils` | file writers (`.hex`, JSON, C++ headers), `config.md` parser | numpy |
| `nmcm_common.nn` | PyTorch example models | torch |

`import nmcm_common` does not import `torch`; install the `torch` extra
(`pip install -e "nmcm/common[torch]"`) to read PyTorch models.

See [`doc/exporter.md`](../../doc/exporter.md). Tests: `python3 -m unittest discover -s nmcm/tests -p "test_*.py"`.
