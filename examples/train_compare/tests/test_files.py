"""The data set and the recipe: generators, the two binary formats and what their readers refuse.

The headers are also packed and unpacked here with struct formats written out from the documented
tables, independently of the modules' own format strings."""

import json
import os
import struct
import sys
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import dataset, recipe  # noqa: E402


class DatasetTest(unittest.TestCase):
    def test_generation_is_deterministic_and_balanced(self):
        for name in ("mobilenet", "lstm"):
            config = support.tiny_config(name)
            first = dataset.generate(config, 40, 20, 3)
            again = dataset.generate(config, 40, 20, 3)
            other = dataset.generate(config, 40, 20, 4)
            np.testing.assert_array_equal(first.train_samples, again.train_samples)
            np.testing.assert_array_equal(first.eval_labels, again.eval_labels)
            self.assertFalse(np.array_equal(first.train_samples, other.train_samples))
            self.assertFalse(np.array_equal(first.train_samples[:20], first.eval_samples))
            counts = np.bincount(first.train_labels, minlength=config.classes)
            self.assertLessEqual(int(counts.max() - counts.min()), 1)
            self.assertEqual(first.elements, int(np.prod(config.input_shape)))

    def test_images_are_bytes_and_sequences_float32(self):
        images = dataset.generate(support.tiny_config("mobilenet"), 8, 4)
        self.assertEqual(images.encoding, dataset.ENCODING_U8)
        self.assertEqual(images.train_samples.dtype, np.uint8)
        self.assertEqual(images.dims, (3, 16, 16))
        self.assertEqual(images.scale, float(np.float32(1.0 / 255.0)))
        self.assertGreater(int(images.train_samples.max()) - int(images.train_samples.min()), 100)
        sequences = dataset.generate(support.tiny_config("gru"), 8, 4)
        self.assertEqual(sequences.encoding, dataset.ENCODING_F32)
        self.assertEqual(sequences.train_samples.dtype, np.float32)
        self.assertEqual(sequences.dims, (6, 1, 3))

    def test_conversion_to_float_is_one_float32_multiplication(self):
        config = support.tiny_config("mobilenet")
        data = dataset.generate(config, 6, 3)
        inputs = data.samples_float("train", config.input_shape)
        self.assertEqual(inputs.dtype, np.float32)
        self.assertEqual(inputs.shape, (6, 3, 16, 16))
        scale = np.float32(data.scale)
        for index in ((0, 0, 0, 0), (5, 2, 15, 15), (3, 1, 7, 9)):
            stored = data.train_samples[index[0]].reshape(3, 16, 16)[index[1:]]
            self.assertEqual(inputs[index], np.float32(stored) * scale)
        targets = data.targets("eval")
        self.assertEqual(targets.shape, (3, config.classes))
        np.testing.assert_array_equal(np.argmax(targets, axis=1), data.labels("eval"))
        np.testing.assert_array_equal(targets.sum(axis=1), np.ones(3))
        with self.assertRaises(dataset.DatasetError):
            data.samples_float("train", (3, 8, 8))

    def test_file_layout(self):
        config = support.tiny_config("lstm")
        data = dataset.generate(config, 5, 2)
        content = dataset.encode(data)
        # The header as the table in dataset.py describes it.
        fields = struct.unpack_from("<4s H H B B H I I I I I I f I I", content)
        self.assertEqual(struct.calcsize("<4s H H B B H I I I I I I f I I"), 48)
        self.assertEqual(fields[:6], (b"TCDS", 1, 48, 1, 0, config.classes))
        self.assertEqual(fields[6:12], (6, 1, 3, 18, 5, 2))
        self.assertEqual(fields[12], 1.0)
        self.assertEqual(fields[13], 18 * 4 + 1)
        self.assertEqual(fields[14], zlib.crc32(content[48:], zlib.crc32(content[:44])))
        self.assertEqual(len(content), 48 + 7 * 73)
        # Record 5 is the first evaluation sample: 18 float32 values, then the label.
        record = content[48 + 5 * 73 : 48 + 6 * 73]
        np.testing.assert_array_equal(np.frombuffer(record[:72], "<f4"), data.eval_samples[0])
        self.assertEqual(record[72], data.eval_labels[0])

        images = dataset.generate(support.tiny_config("mobilenet"), 3, 1)
        content = dataset.encode(images)
        fields = struct.unpack_from("<4s H H B B H I I I I I I f I I", content)
        self.assertEqual((fields[3], fields[9], fields[13]), (0, 768, 769))
        self.assertEqual(struct.pack("<f", fields[12]).hex(), "8180803b")  # float32(1 / 255)
        self.assertEqual(content[48 : 48 + 768], images.train_samples[0].tobytes())

    def test_round_trip_and_rejections(self):
        for name in ("mobilenet", "gru"):
            data = dataset.generate(support.tiny_config(name), 7, 3)
            content = dataset.encode(data)
            decoded = dataset.decode(content)
            self.assertEqual((decoded.dims, decoded.classes, decoded.encoding, decoded.scale), (data.dims, data.classes, data.encoding, data.scale))
            np.testing.assert_array_equal(decoded.train_samples, data.train_samples)
            np.testing.assert_array_equal(decoded.eval_samples, data.eval_samples)
            np.testing.assert_array_equal(decoded.eval_labels, data.eval_labels)
            damaged = bytearray(content)
            damaged[60] ^= 1
            with self.assertRaisesRegex(dataset.DatasetError, "checksum"):
                dataset.decode(bytes(damaged))
            with self.assertRaisesRegex(dataset.DatasetError, "file size"):
                dataset.decode(content[:-1])
            with self.assertRaisesRegex(dataset.DatasetError, "shorter"):
                dataset.decode(content[:20])
            with self.assertRaisesRegex(dataset.DatasetError, "version 1"):
                dataset.decode(b"XXXX" + content[4:])
        with self.assertRaises(dataset.DatasetError):
            dataset.generate(support.tiny_config("gru"), 0, 3)
        data.train_labels[0] = 200
        with self.assertRaisesRegex(dataset.DatasetError, "label"):
            dataset.encode(data)

    def test_classes_can_be_told_apart(self):
        """A nearest-class-mean classifier on simple statistics is far better than chance."""
        config = support.tiny_config("mobilenet", classes=6)
        data = dataset.generate(config, 120, 60)

        def statistics(samples):
            images = samples.reshape(samples.shape[0], 3, -1).astype(np.float64)
            return np.concatenate([images.mean(axis=2), images.std(axis=2)], axis=1)

        train, evaluation = statistics(data.train_samples), statistics(data.eval_samples)
        means = np.stack([train[data.train_labels == k].mean(axis=0) for k in range(config.classes)])
        predicted = np.argmin(((evaluation[:, None, :] - means[None]) ** 2).sum(axis=2), axis=1)
        self.assertGreater(np.mean(predicted == data.eval_labels), 0.6)


class RecipeTest(unittest.TestCase):
    def test_defaults_per_architecture(self):
        head = recipe.make(support.tiny_config("mobilenet"))
        self.assertEqual((head.mode, head.loss, head.optimizer, head.bptt_window), ("last_layer", "softmax_cross_entropy", "sgd", 0))
        self.assertEqual((head.gradient_clip_norm, head.sample_order, head.training_data_type), (0.0, "sequential", "fp32"))
        config = support.tiny_config("lstm")
        full = recipe.make(config)
        self.assertEqual((full.mode, full.bptt_window), ("full", config.seq_len))
        self.assertEqual(recipe.trained_names(head, support.tiny_config("mobilenet")), ["classifier.weight", "classifier.bias"])
        self.assertEqual(len(recipe.trained_names(full, config)), 6)
        self.assertEqual(recipe.trained_names(recipe.make(config, {"mode": "last_layer", "bptt_window": 0}), config), ["classifier.weight", "classifier.bias"])

    def test_int8_is_a_data_type_of_a_mobilenet_recipe(self):
        config = support.tiny_config("mobilenet")
        self.assertFalse(recipe.make(config).quantized)
        plan = recipe.make(config, {"inference_data_type": "int8", "training_data_type": "int8", "steps": 3})
        self.assertTrue(plan.quantized)
        self.assertEqual(recipe.trained_names(plan, config), ["classifier.weight", "classifier.bias"])
        # The two type codes of recipe.bin: 0 = int8.
        self.assertEqual(struct.unpack_from("<BB", recipe.encode(plan, 5), 11), (0, 0))
        packed = recipe.decode(recipe.encode(plan, 5))
        self.assertEqual((packed.recipe.inference_data_type, packed.recipe.training_data_type), ("int8", "int8"))
        self.assertTrue(recipe.from_json(plan.to_json(), config).quantized)

    def test_floats_are_float32_values(self):
        plan = recipe.make(support.tiny_config("gru"), {"learning_rate": 0.1, "gradient_clip_norm": 0.3})
        self.assertEqual(plan.learning_rate, float(np.float32(0.1)))
        self.assertNotEqual(plan.learning_rate, 0.1)
        self.assertEqual(plan.gradient_clip_norm, float(np.float32(0.3)))
        self.assertEqual(plan.epsilon, float(np.float32(1e-8)))

    def test_what_a_recipe_must_not_ask_for(self):
        mobilenet, gru = support.tiny_config("mobilenet"), support.tiny_config("gru")
        for config, overrides, message in (
            (mobilenet, {"mode": "full"}, "last_layer"),
            (mobilenet, {"bptt_window": 4}, "bptt_window must be 0"),
            (gru, {"bptt_window": 0}, "bptt_window >= 1"),
            (gru, {"optimizer": "rmsprop"}, "optimizer must be one of"),
            (gru, {"loss": "cross_entropy"}, "loss must be one of"),
            (gru, {"learning_rate": 0.0}, "learning_rate must be positive"),
            (gru, {"learning_rate": float("nan")}, "finite"),
            (gru, {"momentum": 1.0}, r"\[0, 1\)"),
            (gru, {"steps": 0}, "at least 1"),
            (gru, {"steps": 2.5}, "non-negative integer"),
            (gru, {"micro_batch_size": True}, "non-negative integer"),
            (gru, {"training_data_type": "int8"}, "both be fp32 or both be int8"),
            (gru, {"inference_data_type": "fp16"}, "both be fp32 or both be int8"),
            (mobilenet, {"inference_data_type": "int8"}, "both be fp32 or both be int8"),
            (mobilenet, {"inference_data_type": "fp16", "training_data_type": "fp16"}, "both be fp32 or both be int8"),
            (gru, {"inference_data_type": "int8", "training_data_type": "int8"}, "int8 is available for mobilenet only"),
            (gru, {"recurrent_state_mode": "keep_across_calls"}, "reset_per_call"),
            (gru, {"sample_order": "random"}, "sample_order"),
            (gru, {"gradient_clip_norm": -1.0}, "negative"),
            (gru, {"weight_decay": 0.1}, "unknown recipe field"),
        ):
            with self.subTest(**overrides):
                with self.assertRaisesRegex(recipe.RecipeError, message):
                    recipe.make(config, overrides)

    def test_json_round_trip(self):
        config = support.tiny_config("lstm")
        plan = recipe.make(config, {"optimizer": "adam", "learning_rate": 0.01, "steps": 7, "sample_order": "shuffled", "shuffle_seed": 5})
        document = json.loads(plan.to_json())
        self.assertEqual((document["format"], document["version"]), ("edgeist-train-compare-recipe", 1))
        self.assertEqual(recipe.from_json(plan.to_json(), config), plan)
        # Floats are written the short way and still give the same float32 values.
        self.assertEqual((document["learning_rate"], document["momentum"], document["epsilon"]), (0.01, 0.9, 1e-08))
        self.assertNotEqual(plan.learning_rate, 0.01)
        self.assertEqual(recipe.from_json('{"steps": 3}', config).steps, 3)  # everything else keeps its default
        for text, message in (("[1]", "JSON object"), ("{", "not valid JSON"), ('{"format": "other"}', "format"), ('{"version": 2}', "version")):
            with self.assertRaisesRegex(recipe.RecipeError, message):
                recipe.from_json(text, config)

    def test_sample_order(self):
        config = support.tiny_config("gru")
        plan = recipe.make(config, {"steps": 5, "micro_batch_size": 4})
        np.testing.assert_array_equal(recipe.sample_order(plan, 6), np.arange(20) % 6)
        shuffled = recipe.make(config, {"steps": 5, "micro_batch_size": 4, "sample_order": "shuffled", "shuffle_seed": 2})
        order = recipe.sample_order(shuffled, 6)
        self.assertEqual(order.shape, (20,))
        for first in (0, 6, 12):  # every pass over the train split visits every sample once
            self.assertEqual(sorted(order[first : first + 6].tolist()), list(range(6)))
        np.testing.assert_array_equal(order, recipe.sample_order(shuffled, 6))
        other = recipe.make(config, {"steps": 5, "micro_batch_size": 4, "sample_order": "shuffled", "shuffle_seed": 3})
        self.assertFalse(np.array_equal(order, recipe.sample_order(other, 6)))
        self.assertFalse(np.array_equal(order[:6], order[6:12]))

    def test_packed_layout(self):
        config = support.tiny_config("gru")
        plan = recipe.make(
            config,
            {"optimizer": "adam", "loss": "mse", "learning_rate": 0.125, "steps": 3, "micro_batch_size": 2, "bptt_window": 4, "gradient_clip_norm": 1.5},
        )
        content = recipe.encode(plan, 5)
        layout = "<4s H H B B B B B B H I I I f f f f f f I I I"
        self.assertEqual(struct.calcsize(layout), 64)
        fields = struct.unpack_from(layout, content)
        self.assertEqual(fields[:3], (b"TCRC", 1, 64))
        self.assertEqual(fields[3:10], (1, 2, 2, 2, 2, 0, 0))  # full, mse, adam, fp32, fp32, reset_per_call, reserved
        self.assertEqual(fields[10:13], (2, 3, 4))
        self.assertEqual(fields[13], 0.125)
        self.assertEqual(fields[14:18], tuple(float(np.float32(v)) for v in (0.9, 0.9, 0.999, 1e-8)))
        self.assertEqual(fields[18], 1.5)
        self.assertEqual(fields[19:21], (6, 5))
        self.assertEqual(fields[21], zlib.crc32(content[64:], zlib.crc32(content[:60])))
        self.assertEqual(struct.unpack_from("<6I", content, 64), (0, 1, 2, 3, 4, 0))
        self.assertEqual(len(content), 64 + 6 * 4)
        self.assertEqual(struct.unpack_from("<B", recipe.encode(recipe.make(config, {"mode": "last_layer", "bptt_window": 0}), 5), 8), (2,))

    def test_packed_round_trip_and_rejections(self):
        config = support.tiny_config("lstm")
        plan = recipe.make(config, {"optimizer": "momentum", "momentum": 0.8, "steps": 4, "sample_order": "shuffled"})
        content = recipe.encode(plan, 9)
        packed = recipe.decode(content)
        self.assertEqual(packed.train_count, 9)
        np.testing.assert_array_equal(packed.order, recipe.sample_order(plan, 9))
        for name in ("mode", "loss", "optimizer", "learning_rate", "momentum", "beta1", "beta2", "epsilon", "micro_batch_size", "steps", "bptt_window", "gradient_clip_norm"):
            self.assertEqual(getattr(packed.recipe, name), getattr(plan, name), name)
        damaged = bytearray(content)
        damaged[28] ^= 1  # learning rate
        with self.assertRaisesRegex(recipe.RecipeError, "checksum"):
            recipe.decode(bytes(damaged))
        with self.assertRaisesRegex(recipe.RecipeError, "file size"):
            recipe.decode(content + b"\0\0\0\0")
        with self.assertRaisesRegex(recipe.RecipeError, "version 1"):
            recipe.decode(b"TCRX" + content[4:])
        with self.assertRaisesRegex(recipe.RecipeError, "sample order"):
            recipe.encode(plan, 9, np.zeros(3, dtype=np.uint32))
        with self.assertRaisesRegex(recipe.RecipeError, "sample order"):
            recipe.encode(plan, 9, np.full(plan.steps * plan.micro_batch_size, 9, dtype=np.uint32))


if __name__ == "__main__":
    unittest.main()
