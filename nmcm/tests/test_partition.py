"""Partition images (``doc/file_format.md`` section 3.3): writing, reading, splitting and joining.

A partition image holds the parameter blocks of one layer range of a model and the
headers of all layers; it is the image one node of a cluster embeds. These tests cut
every partition of exported models (chains, residual graphs, MobileNetV3 with
squeeze-and-excitation, stacked recurrent layers, int8 with weight scales, frozen
blocks) and check what the images hold, that the reader gives every layer the header of
the complete image, that the trainable images of a table are the complete trainable
image one behind the other, and that joining the images of a table gives the complete
images back, byte for byte. The three readers agree on single broken images in
``format_cases.py`` (``partition_*``).
"""

import os
import sys
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    IN_LAYER_OFFSETS,
    MODEL_FLAG_PARTITION_IMAGE,
    FormatError,
    UnrepresentableError,
    WriterOptions,
    join_partitions,
    json_objects,
    read_model,
    split_model,
    to_graph,
    trainable_window,
    valid_cuts,
    write_model,
    write_partition,
)
from nmcm_common.passes import U8Input  # noqa: E402


def models() -> list[tuple[str, bytes, bytes]]:
    """``(name, model image, trainable image)`` of exported models of every kind."""
    result = []

    def add(name: str, graph, options: ExportOptions, calibration=None) -> None:
        images = export_graph(graph, options, calibration).images
        result.append((name, images.model, images.trainable))

    add("mlp", support.mlp(), ExportOptions())
    add("cnn_float16", support.small_cnn(), ExportOptions(param_encoding="float16"))
    add("mobilenet_v2_frozen_features", support.mobilenet_v2_like(), ExportOptions(fold_batchnorm=True, fuse_activations=True, frozen_placement="model"))
    v3 = support.mobilenet_v3_like()
    for node in v3.nodes[:-1]:
        for param in node.params.values():
            param.trainable = False
    add("mobilenet_v3_head", v3, ExportOptions(fold_batchnorm=True, fuse_activations=True, frozen_placement="model"))
    add("lstm_stack", support.recurrent_classifier("LSTM", layers=3), ExportOptions())
    calibration = support.inputs_for(support.mobilenet_v1_like(), 8)
    pixels = np.clip(np.round(calibration * 40 + 128), 0, 255).astype(np.uint8)
    add("mobilenet_v1_int8", support.mobilenet_v1_like(), ExportOptions(fold_batchnorm=True, quantize=True, u8_input=U8Input(scale=1 / 40)), pixels)
    return result


def boundaries(decoded) -> list[int]:
    return [0] + valid_cuts(decoded) + [len(decoded.layers)]


class PartitionImageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = models()

    def test_every_partition_holds_its_own_layers(self):
        cut = 0
        for name, model, trainable in self.models:
            complete = read_model(model, trainable)
            bounds = boundaries(complete)
            for i, first in enumerate(bounds[:-1]):
                for last in bounds[i + 1 :]:
                    with self.subTest(model=name, first=first, last=last):
                        images = write_partition(model, trainable, first, last)
                        cut += 1
                        self.assertEqual(images.partition, (first, last))
                        decoded = read_model(images.model, images.trainable)
                        descriptor = decoded.partition
                        self.assertTrue(decoded.header["flags"] & MODEL_FLAG_PARTITION_IMAGE)
                        self.assertEqual((descriptor["firstLayer"], descriptor["lastLayer"]), (first, last))
                        self.assertEqual((descriptor["completeModelBytes"], descriptor["completeModelCrc"]), (len(model), zlib.crc32(model)))
                        self.assertEqual(
                            (descriptor["completeTrainableBytes"], descriptor["completeTrainableCrc"]), (len(trainable), zlib.crc32(trainable))
                        )
                        offset, size = trainable_window(complete, first, last)
                        self.assertEqual((descriptor["trainableOffset"], descriptor["trainableBytes"]), (offset, size))
                        self.assertEqual(images.trainable, trainable[offset : offset + size])
                        self.assertEqual(valid_cuts(decoded), valid_cuts(complete))
                        self.assertEqual(len(decoded.layers), len(complete.layers))
                        for layer, original in zip(decoded.layers, complete.layers):
                            self.assertEqual(layer.offset % 4, 0)
                            self.assertEqual(layer.present, first <= layer.index < last)
                            self.assertEqual(decoded.holds_parameters(layer.index), layer.present)
                            self.assertEqual(layer.sources, original.sources)
                            stored = {key: value for key, value in layer.fields.items() if key not in IN_LAYER_OFFSETS}
                            self.assertEqual(stored, {key: value for key, value in original.fields.items() if key not in IN_LAYER_OFFSETS})
                            if layer.present:
                                self.assertEqual(images.model[layer.offset : layer.offset + original.size], model[original.offset : original.offset + original.size])
                                for block in ("weights_frozen", "bias_frozen", "weights_trainable", "bias_trainable", "weight_scales"):
                                    mine, theirs = getattr(layer, block), getattr(original, block)
                                    self.assertEqual(mine is None, theirs is None)
                                    if mine is not None:
                                        np.testing.assert_array_equal(mine, theirs)
                            else:
                                self.assertEqual(layer.size, -(-(layer.header_size + 2 * layer.fields["predecessorNr"]) // 4) * 4)
                                self.assertTrue(all(layer.fields.get(key, 0) == 0 for key in IN_LAYER_OFFSETS))
                                for block in ("weights_frozen", "bias_frozen", "weights_trainable", "bias_trainable", "weight_scales"):
                                    self.assertIsNone(getattr(layer, block))
                        # The JSON description names the partition; the graph needs every parameter.
                        self.assertEqual(json_objects(decoded, include_data=False)[0]["partition"]["firstLayer"], first)
                        if (first, last) != (0, len(complete.layers)):
                            with self.assertRaisesRegex(UnrepresentableError, "partition image"):
                                to_graph(decoded)
        self.assertGreater(cut, 200)

    def test_split_and_join_give_the_complete_images_back(self):
        for name, model, trainable in self.models:
            complete = read_model(model, trainable)
            bounds = boundaries(complete)
            tables = [[0], bounds[:-1], [0] + bounds[1:-1:2]]
            for starts in tables:
                with self.subTest(model=name, starts=starts):
                    parts = split_model(model, trainable, starts)
                    self.assertEqual(b"".join(part.trainable for part in parts), trainable)
                    joined = join_partitions(parts)
                    self.assertEqual(joined.model, model)
                    self.assertEqual(joined.trainable, trainable)
                    # In any order, and as pairs of bytes.
                    joined = join_partitions([(part.model, part.trainable) for part in reversed(parts)])
                    self.assertEqual((joined.model, joined.trainable), (model, trainable))
                    # The image of the whole model reads back as the model.
                    self.assertEqual(len(to_graph(read_model(join_partitions(parts).model, trainable)).nodes), len(complete.layers))

    def test_what_cannot_be_cut(self):
        name, model, trainable = self.models[2]  # MobileNetV2 with residual blocks
        complete = read_model(model, trainable)
        cuts = set(valid_cuts(complete))
        inside = next(boundary for boundary in range(1, len(complete.layers)) if boundary not in cuts)
        with self.assertRaisesRegex(FormatError, "skip connection"):
            write_partition(model, trainable, 0, inside)
        with self.assertRaisesRegex(FormatError, "non-empty"):
            write_partition(model, trainable, 3, 3)
        with self.assertRaisesRegex(FormatError, "non-empty"):
            write_partition(model, trainable, 0, len(complete.layers) + 1)
        images = write_partition(model, trainable, 0, min(cuts))
        with self.assertRaisesRegex(FormatError, "partition image already"):
            write_partition(images.model, images.trainable, 0, 1)
        layout2 = write_model(support.mlp(), WriterOptions(layout=2))
        with self.assertRaisesRegex(FormatError, "layout 3"):
            write_partition(layout2.model, layout2.trainable, 0, 1)
        with self.assertRaisesRegex(FormatError, "starts at layer 0"):
            split_model(model, trainable, [1, 4])
        with self.assertRaisesRegex(FormatError, "increasing"):
            split_model(model, trainable, [0, 4, 4])

    def test_what_cannot_be_joined(self):
        _, model, trainable = self.models[0]
        parts = split_model(model, trainable, [0, 1, 2])  # Linear | ReLU | Linear, Softmax
        with self.assertRaisesRegex(FormatError, "without gaps"):
            join_partitions([parts[0], parts[2]])
        with self.assertRaisesRegex(FormatError, "up to its last layer"):
            join_partitions(parts[:2])
        with self.assertRaisesRegex(FormatError, "without gaps"):
            join_partitions(parts + [parts[1]])
        _, other_model, other_trainable = self.models[1]
        other = split_model(other_model, other_trainable, [0, 2])
        with self.assertRaisesRegex(FormatError, "different models"):
            join_partitions([parts[0], other[1]])
        with self.assertRaisesRegex(FormatError, "only partition images"):
            join_partitions([(model, trainable)])
        # A trained window joins to images the descriptors do not name: a node's trainable image changed.
        changed = bytearray(parts[2].trainable)
        changed[0] ^= 1
        with self.assertRaisesRegex(FormatError, "trainable image is not the complete"):
            join_partitions([parts[0], parts[1], (parts[2].model, bytes(changed))])

    def test_the_reader_without_a_trainable_image(self):
        _, model, trainable = self.models[0]
        images = write_partition(model, trainable, 2, 4)
        decoded = read_model(images.model)
        self.assertEqual((decoded.partition["firstLayer"], decoded.partition["lastLayer"]), (2, 4))
        self.assertEqual(decoded.trainable_offset, images.partition and decoded.partition["trainableOffset"])
        with self.assertRaisesRegex(FormatError, "does not belong to this partition image"):
            read_model(images.model, trainable)


if __name__ == "__main__":
    unittest.main()
