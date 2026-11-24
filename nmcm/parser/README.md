# Parser

The `Parser`-application parses a pytorch model and generates C++-headers, and required hex-files for use with
C++-applications.

```bash
# plain sequential model (forward hooks), layout 3
python -m nmcm_parser --model model.pth --input_size "(1,28,28)" --hex_out_dir output --header_out_dir output

# model with operations in forward(), skip connections, LSTM or GRU (torch.fx)
python -m nmcm_parser --model model.pth --frontend fx --input_size "(3,96,96)" --fold_batchnorm --fuse_activations

# a framework-neutral graph file, no pytorch needed
python -m nmcm_parser --graph model.npz
```

Outputs: `model.hex` (model image), `model_trainable.hex` (trainable image), `model.json`,
`model_types.h`, `model_structs.h`, `model_enums.h`.

| Option | Default | |
| --- | --- | --- |
| `--model` / `--graph` | | pytorch model saved with `torch.save(model, path)`, or a graph file |
| `--input_size` | `(1,28,28)` | shape of one input sample, without the batch dimension |
| `--frontend hooks\|fx` | `hooks` | how the pytorch model is read |
| `--batch_dim` | 0 | position of the batch dimension in the model input (1 for time-major sequences) |
| `--verify_frontend` | on | compare the graph with the pytorch model on random inputs |
| `--layout 2\|3` | 3 | model format layout |
| `--format_version` | `03.00.00` / `02.00.00` | content of the version field |
| `--config` | none | layout description (`config.md`): selects the version, is checked against the layout tables |
| `--param_encoding float32\|float16` | `float32` | encoding of float parameters |
| `--frozen_placement trainable\|model` | `trainable` | where parameters with `requires_grad=False` are stored |
| `--fold_batchnorm` | off | fold BatchNorm into the Conv2d/Linear in front of it |
| `--fuse_activations` | off | fuse activations into Conv2d/Linear/Add (layout 3) |
| `--fuse_hardswish frozen\|never` | `frozen` | where HardSwish may be fused |
| `--split_recurrent` | on | split stacked LSTM/GRU into single layers |
| `--freeze_all` | off | treat all parameters as frozen |
| `--quantize`, `--calibration_data`, `--conv_weight_scales`, `--quantization_tolerance` | off | int8 quantisation |
| `--inference_u8`, `--u8_scale`, `--u8_mean`, `--u8_std`, `--u8_allow_border_mismatch` | off | 8-bit pixel input |
| `--verify` | on | verify every pass and the written files with the numpy reference executor |
| `--hex_out_dir`, `--header_out_dir` | `output` | destination directories |
| `--headers`, `--json`, `--json_data` | on | which files are written |

Switches are turned off with `--no-<name>`, e.g. `--no-headers`. All options, what each pass does and what is
supported are described in [`doc/exporter.md`](../../doc/exporter.md).

`config.md` (layout 3) and `config_layout2.md` (layout 2) describe the binary layout field by field. They are
generated from `nmcm_common.nmcf.layout` and no longer drive the writer: the C++ runtime reads fixed structures.
