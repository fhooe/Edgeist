"""The int8 case: its export, the simulation of the device's quantised training, and its comparison.

That the device computes what the simulation computes is tested by the flows of ``run_flow.py``
(``mobilenet_int8*``). Here the simulation is checked against the exporter's simulation of the
forward pass and against an implementation of the training in plain loops."""

import contextlib
import io
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import arch, case, comparison, device_log, int8_backend, numpy_backend, recipe, result  # noqa: E402
from nmcm_common.executor.quantized import run_quantized_u8  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import compare  # noqa: E402
import export_case  # noqa: E402
import train_pc  # noqa: E402
from test_case import run_script  # noqa: E402

INT8 = {"inference_data_type": "int8", "training_data_type": "int8"}


def f32(value) -> float:
    """``value`` rounded to float32, as a Python float."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def round_half_away(value: float) -> float:
    return math.copysign(math.floor(abs(value) + 0.5), value)


def quantize(value: float, scale: float, zero_point: int = 0) -> int:
    """quantize_int8 of the runtime for a finite float32 value: the division in float32."""
    return int(max(-128.0, min(127.0, round_half_away(f32(value / scale)) + zero_point)))


def plain_training(head: int8_backend.Head, features: np.ndarray, targets: np.ndarray, order: np.ndarray, plan: recipe.Recipe):
    """The training of ``int8_backend.train`` for the loss ``mse`` with ``sgd`` or ``momentum``, one number at a time.

    Float32 arithmetic is emulated with correctly rounded float64 operations, as
    ``tools/golden_quant.py`` does. Returns the step losses, the int8 weights and the bias.
    """
    outputs, inputs = head.codes.shape
    codes = [[int(q) for q in row] for row in head.codes]
    scales = [float(scale) for scale in head.weight_scales]
    bias = [float(b) for b in head.bias]
    in_scale, in_zero = float(head.input_scale), head.input_zero_point
    out_scale, out_zero = float(head.output_scale), head.output_zero_point
    lr, momentum = float(plan.learning_rate), float(plan.momentum)
    grid = 1.0 / 64.0
    velocity_w = [[0.0] * inputs for _ in range(outputs)]
    velocity_b = [0.0] * outputs
    batch = plan.micro_batch_size
    mean = f32(1.0 / batch)
    losses = []
    for step in range(plan.steps):
        grad_w = [[0.0] * inputs for _ in range(outputs)]
        grad_b = [0.0] * outputs
        loss_sum = 0.0
        for index in order[step * batch : (step + 1) * batch]:
            x_q = [int(q) for q in features[index]]
            z = []
            for o in range(outputs):
                acc = sum((x_q[i] - in_zero) * codes[o][i] for i in range(inputs))
                value = f32(f32(f32(f32(float(acc)) * in_scale) * scales[o]) + bias[o])
                z.append(f32((quantize(value, out_scale, out_zero) - out_zero) * out_scale))
            loss = 0.0
            for o in range(outputs):
                difference = f32(z[o] - float(targets[index][o]))
                loss = f32(loss + f32(difference * difference))
            loss_sum = f32(loss_sum + f32(loss / outputs))
            factor = f32(2.0 / outputs)
            for o in range(outputs):
                g = f32(quantize(f32(factor * f32(z[o] - float(targets[index][o]))), grid) * grid)
                grad_b[o] = f32(quantize(f32(grad_b[o] + g), grid) * grid)
                for i in range(inputs):
                    x = f32((x_q[i] - in_zero) * in_scale)
                    grad_w[o][i] = f32(quantize(f32(grad_w[o][i] + f32(g * x)), grid) * grid)
        losses.append(f32(loss_sum / batch))

        def update(param: float, gradient: float, velocity: float) -> tuple[float, float]:
            gradient = f32(gradient * mean)
            if plan.optimizer == "momentum":
                velocity = f32(f32(momentum * velocity) + gradient)
                gradient = velocity
            return f32(param - f32(lr * gradient)), velocity

        for o in range(outputs):
            for i in range(inputs):
                weight, velocity_w[o][i] = update(f32(float(codes[o][i]) * scales[o]), grad_w[o][i], velocity_w[o][i])
                codes[o][i] = quantize(weight, scales[o])
            bias[o], velocity_b[o] = update(bias[o], grad_b[o], velocity_b[o])
    return losses, codes, bias


class Int8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="train_compare_test_")
        cls.config = support.tiny_config("mobilenet")
        cls.path = os.path.join(cls.directory, "int8")
        cls.manifest = case.export_case(cls.path, cls.config, dict(INT8, steps=6), train_count=24, eval_count=12)
        cls.case = case.load_case(cls.path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, True)

    def export(self, name, overrides, config=None, **arguments):
        path = os.path.join(self.directory, name)
        arguments.setdefault("train_count", 24)
        arguments.setdefault("eval_count", 12)
        case.export_case(path, config or self.config, dict(INT8, **overrides), **arguments)
        return case.load_case(path)

    def pixels(self, split="train"):
        samples = self.case.data.train_samples if split == "train" else self.case.data.eval_samples
        return samples.reshape((-1,) + tuple(self.config.input_shape))

    # --- export ---------------------------------------------------------------------------------

    def test_the_exported_model(self):
        manifest, loaded = self.manifest, self.case
        self.assertEqual(manifest["data_type"], "int8")
        self.assertEqual((manifest["recipe"]["inference_data_type"], manifest["recipe"]["training_data_type"]), ("int8", "int8"))
        self.assertTrue(loaded.packed.recipe.quantized)
        self.assertEqual(manifest["dataset"]["encoding"], "u8")
        graph = int8_backend.load_graph(self.path)
        self.assertTrue(graph.is_quantized())
        # The inference_u8 convention: a pixel step is the scale of the 8-bit samples, pixel 0 is -128.
        self.assertEqual(np.float32(graph.input_scale), np.float32(loaded.data.scale))
        self.assertEqual(graph.input_zero_point, -128)
        quantization = manifest["quantization"]
        self.assertEqual((quantization["input_zero_point"], quantization["conv_weight_scales"], quantization["gradient_scale"]), (-128, "per-channel", 1.0 / 64.0))
        self.assertEqual(np.float32(quantization["input_scale"]), np.float32(loaded.data.scale))
        # Convolutions: int8 weights with one scale per output channel, frozen in the model image.
        for index, node in enumerate(graph.nodes[:-1]):
            if node.kind == "Conv2d":
                self.assertEqual(node.params["weight"].data.dtype, np.int8, index)
                self.assertEqual(np.asarray(node.weight_scales).size, node.params["weight"].data.shape[0], index)
                self.assertEqual(node.params["bias"].data.dtype, np.float32, index)
                self.assertFalse(node.has_trainable_params(), index)
            self.assertGreater(node.output_scale, 0.0, index)
        self.assertEqual({entry["image"] for entry in manifest["parameter_map"][:-1]}, {"model"})
        self.assertEqual(manifest["parameter_map"][-1]["image"], "trainable")
        self.assertEqual(manifest["parameter_map"][-1]["weight_encoding"], "int8")
        self.assertEqual(
            [check.split(":")[0] for check in manifest["export"]["verification"]],
            [
                "fold BatchNorm, with the rehearsed classifier",
                "fuse activations, with the rehearsed classifier",
                "int8 quantisation against the float model (inference_u8), with the rehearsed classifier",
                "written images decoded and simulated in int8",
            ],
        )
        self.assertIn("max |difference| = 0.000e+00", manifest["export"]["verification"][-1])

    def test_the_classifier_has_the_ranges_of_a_rehearsal(self):
        manifest, loaded = self.manifest, self.case
        head = manifest["quantization"]["classifier"]
        # The rehearsal is the fp32 training of the recipe on the PC.
        fp32 = numpy_backend.train(self.config, loaded.state, loaded.data, loaded.packed.recipe, loaded.packed.order)
        largest = float(np.abs(fp32.state["classifier.weight"]).max())
        self.assertEqual(head["rehearsal"]["max_abs_weight"], largest)
        self.assertEqual((head["rehearsal"]["steps"], head["rehearsal"]["correct_after"]), (6, fp32.after.correct))
        # The exporter's rule for a weight scale, applied to the rehearsed classifier.
        self.assertEqual(np.float32(head["weight_scale"]), np.float32(largest / 127.0))
        self.assertAlmostEqual(head["weight_limit"], largest, delta=1e-6 * largest)
        self.assertGreater(largest, 2.0 * float(np.abs(loaded.state["classifier.weight"]).max()))  # training makes the weights grow
        low, high = head["output_range"]
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertAlmostEqual((high - low) / 255.0, head["output_scale"], places=6)

        # The trainable image: the initial weights on the grid of that scale, and the initial bias as it is.
        with open(os.path.join(self.path, "model_trainable.hex"), "rb") as handle:
            image = handle.read()
        weights = loaded.state["classifier.weight"]
        self.assertEqual(len(image), weights.size + 4 * weights.shape[0])
        codes = np.frombuffer(image[: weights.size], dtype=np.int8).reshape(weights.shape)
        # As the exporter rounds weights: in float64, halves away from zero, within +-127.
        scale = float(np.float32(head["weight_scale"]))
        expected = np.clip([[round_half_away(float(w) / scale) for w in row] for row in weights], -127, 127)
        np.testing.assert_array_equal(codes, expected)
        np.testing.assert_allclose(codes * np.float32(head["weight_scale"]), weights, atol=0.5001 * head["weight_scale"])
        self.assertEqual(head["initial_codes"], [int(codes.min()), int(codes.max())])
        np.testing.assert_array_equal(np.frombuffer(image[weights.size :], dtype="<f4"), loaded.state["classifier.bias"])
        self.assertEqual(manifest["board"]["weights_sram_bytes"], len(image))
        # weights.npz is the float model, the same as that of the fp32 case.
        floating = case.export_case(os.path.join(self.directory, "fp32"), self.config, {"steps": 6}, train_count=24, eval_count=12)
        self.assertEqual(floating["files"]["weights.npz"]["crc32"], manifest["files"]["weights.npz"]["crc32"])
        self.assertEqual(floating["files"]["dataset.bin"]["crc32"], manifest["files"]["dataset.bin"]["crc32"])
        self.assertEqual((floating["data_type"], floating["quantization"]), ("fp32", None))
        self.assertLess(manifest["files"]["model.hex"]["bytes"], floating["files"]["model.hex"]["bytes"] / 2)

        text = case.summary(manifest, self.path)
        self.assertIn("Quantisation: int8 with the scales in the model, per-channel weight scales, float32 bias, 8-bit input (inference_u8", text)
        self.assertIn("these ranges are from a rehearsal of the recipe in fp32 on the PC", text)
        self.assertIn("inference and training in int8", text)
        self.assertNotIn("Quantisation", case.summary(floating, self.path))

    def test_a_recipe_that_diverges_in_the_rehearsal_is_reported(self):
        with self.assertRaisesRegex(case.CaseError, "rehearsal of the recipe in fp32 on the PC.*not finite"):
            case.export_case(os.path.join(self.directory, "diverging"), self.config, dict(INT8, loss="mse", learning_rate=1.0e30), train_count=24, eval_count=12)
        arguments = ["--arch", "mobilenet", "--out", os.path.join(self.directory, "diverging"), "--data-type", "int8", "--width", "0.125", "--input-size", "16",
                     "--loss", "mse", "--learning-rate", "1e30"]  # fmt: skip
        status, out, err = run_script(export_case.main, arguments)
        self.assertEqual((status, out), (1, ""))
        self.assertRegex(err, "^error: the rehearsal of the recipe")

    def test_int8_is_for_a_mobilenet(self):
        with self.assertRaisesRegex(recipe.RecipeError, "mobilenet only"):
            case.export_case(os.path.join(self.directory, "gru"), support.tiny_config("gru"), dict(INT8))
        status, out, err = run_script(export_case.main, ["--arch", "lstm", "--out", os.path.join(self.directory, "lstm"), "--data-type", "int8"])
        self.assertEqual((status, out), (1, ""))
        self.assertIn("mobilenet only", err)

    # --- the simulation ---------------------------------------------------------------------------

    def test_helpers(self):
        grid = np.float32(1.0 / 64.0)
        values = np.array([0.0, 0.3, 0.5, -0.5, 1.5, -1.5, 2.49, 200.0, -200.0, 127.4, 127.6, -128.4, -128.6], dtype=np.float32) * grid
        expected = np.array([0, 0, 1, -1, 2, -2, 2, 127, -128, 127, 127, -128, -128], dtype=np.float32) * grid
        np.testing.assert_array_equal(int8_backend.gradient_precision(values), expected)  # halves away from zero, clamped like int8
        self.assertEqual(int8_backend.gradient_precision(values).dtype, np.float32)

        rng = np.random.default_rng(0)
        terms = (rng.standard_normal(37) * 1000.0).astype(np.float32)
        loop = np.float32(0.0)
        for term in terms:
            loop = np.float32(loop + term)
        self.assertEqual(int8_backend.sequential_sum(terms), loop)
        self.assertEqual(int8_backend.sequential_sum(np.zeros(0, np.float32)), np.float32(0.0))

        z = rng.standard_normal(5).astype(np.float32) * 3
        target = np.zeros(5, np.float32)
        target[2] = 1.0
        for kind in ("softmax_cross_entropy", "mse", "sigmoid_bce"):
            loss, gradient = int8_backend.sample_loss(kind, z, target)
            losses, gradients = numpy_backend.loss_and_gradient(kind, z[None].astype(np.float64), target[None].astype(np.float64))
            self.assertEqual((type(loss), gradient.dtype), (np.float32, np.float32), kind)
            self.assertAlmostEqual(float(loss), float(losses[0]), delta=1e-5, msg=kind)
            np.testing.assert_allclose(gradient, gradients[0], atol=1e-6, err_msg=kind)

    def test_the_forward_pass_is_the_exporters_simulation(self):
        model = int8_backend.quantized_model(int8_backend.load_graph(self.path))
        self.assertEqual((model.head_index, model.graph.nodes[model.features_index].kind), (len(model.graph.nodes) - 1, "Flatten"))
        pixels = self.pixels("eval")
        features = model.features(pixels)
        self.assertEqual((features.dtype, features.shape), (np.int8, (12, model.head.codes.shape[1])))
        expected = run_quantized_u8(model.graph, pixels)
        np.testing.assert_array_equal(model.head.outputs(features), expected)
        np.testing.assert_array_equal(model.head.outputs(features[3]), expected[3])  # one sample
        np.testing.assert_array_equal(model.head.output_codes(features), run_quantized_u8(model.graph, pixels, return_all=True)[-1])
        description = model.description()
        self.assertEqual((description["input_zero_point"], description["gradient_scale"]), (-128, 1.0 / 64.0))
        self.assertEqual(description["head_weight_scale"], [self.manifest["quantization"]["classifier"]["weight_scale"]])

    def test_the_training_is_what_plain_loops_compute(self):
        for name, overrides in (
            ("mse_sgd", {"loss": "mse", "learning_rate": 1.0, "micro_batch_size": 4, "steps": 5}),
            ("mse_momentum", {"loss": "mse", "optimizer": "momentum", "learning_rate": 0.3, "micro_batch_size": 3, "steps": 5}),
        ):
            with self.subTest(case=name):
                loaded = self.export(name, overrides)
                model = int8_backend.quantized_model(int8_backend.load_graph(loaded.directory))
                features = model.features(loaded.data.train_samples.reshape((-1,) + tuple(self.config.input_shape)))
                losses, codes, bias = plain_training(model.head, features, loaded.data.targets("train"), loaded.packed.order, loaded.packed.recipe)
                run, extras = int8_backend.train(loaded)
                # Nothing here depends on a library function: every bit is the same.
                np.testing.assert_array_equal(extras.codes["classifier.weight"], np.array(codes, dtype=np.int8))
                np.testing.assert_array_equal(run.state["classifier.bias"], np.array(bias, dtype=np.float32))
                np.testing.assert_array_equal(run.step_loss, np.array(losses, dtype=np.float32))
                self.assertFalse(np.array_equal(extras.codes["classifier.weight"], model.head.codes))  # it trained
                self.assertIsNone(extras.closest_rounding)

    def test_a_training_run(self):
        loaded = self.export("run", {"steps": 12})
        run, extras = int8_backend.train(loaded)
        again, _ = int8_backend.train(loaded)
        np.testing.assert_array_equal(run.step_loss, again.step_loss)
        self.assertEqual((run.step_loss.dtype, run.step_loss.shape, run.gradient_norm.shape), (np.float32, (12,), (12,)))
        self.assertGreater(run.after.correct, run.before.correct)
        self.assertLess(run.after.loss, run.before.loss)
        self.assertEqual(run.trained, ["classifier.weight", "classifier.bias"])
        codes = extras.codes["classifier.weight"]
        self.assertEqual(codes.dtype, np.int8)
        scale = np.float32(loaded.manifest["quantization"]["classifier"]["weight_scale"])
        np.testing.assert_array_equal(run.state["classifier.weight"], codes.astype(np.float32) * scale)
        for name, value in loaded.state.items():  # nothing else changed
            if name not in run.trained:
                np.testing.assert_array_equal(run.state[name], value, name)
        self.assertTrue(0.0 <= extras.closest_rounding <= 0.5)
        self.assertTrue(0 <= extras.closest_rounding_step < 12)
        self.assertEqual(extras.saturated_weights, int(np.sum((codes == 127) | (codes == -128))))
        self.assertGreaterEqual(extras.clamped_gradients, 0)
        # It ends near the fp32 training of the same model: that is the point of the rehearsal.
        fp32 = numpy_backend.train(loaded.config, loaded.state, loaded.data, loaded.packed.recipe, loaded.packed.order)
        self.assertLessEqual(abs(run.after.correct - fp32.after.correct), 2)
        self.assertLess(abs(run.after.loss - fp32.after.loss), 0.1 * fp32.before.loss)

        # The other optimizers, losses and gradient clipping run and train.
        for name, overrides in (
            ("adam", {"optimizer": "adam", "learning_rate": 0.03, "loss": "sigmoid_bce", "steps": 8}),
            ("clipped", {"gradient_clip_norm": 0.25, "steps": 8}),
        ):
            with self.subTest(case=name):
                other = self.export(name, overrides)
                trained, _ = int8_backend.train(other)
                self.assertLess(trained.after.loss, trained.before.loss)
                if name == "clipped":
                    self.assertTrue(np.all(trained.gradient_norm > 0.25))  # every step was clipped

    def test_what_the_simulation_refuses(self):
        path = os.path.join(self.directory, "refused")
        case.export_case(path, self.config, {"steps": 2}, train_count=24, eval_count=12)
        floating = case.load_case(path)
        with self.assertRaisesRegex(int8_backend.QuantizedModelError, "fp32 case"):
            int8_backend.train(floating)
        with self.assertRaisesRegex(int8_backend.QuantizedModelError, "carries no quantisation"):
            int8_backend.quantized_model(int8_backend.load_graph(path))

    # --- result, scripts, comparison ----------------------------------------------------------------

    def result_files(self):
        """The int8 result and the fp32 result of the class's case."""
        int8_path, fp32_path = os.path.join(self.path, "pc_int8.npz"), os.path.join(self.path, "pc_numpy.npz")
        run, extras = int8_backend.train(self.case)
        stored = result.save(int8_path, self.case, run, "int8", {}, extras)
        fp32 = numpy_backend.train(self.config, self.case.state, self.case.data, self.case.packed.recipe, self.case.packed.order)
        return stored, result.save(fp32_path, self.case, fp32, "numpy", {}), int8_path, fp32_path

    def log_text(self, pc, change=None, quantization=None):
        """The log of a device that computed exactly the values of the int8 result ``pc``, after ``change``."""
        values = {
            "codes": pc.codes["classifier.weight"].copy(),
            "bias": pc.state["classifier.bias"].copy(),
            "after": pc.outputs_after.copy(),
        }
        if change is not None:
            change(values)
        expected = pc.meta["quantization"]
        if quantization is None:
            quantization = {key: expected[key] for key in ("input_scale", "input_zero_point", "gradient_scale")}
        labels = pc.eval_labels
        evaluations = {"before": (pc.outputs_before, labels, pc.meta["loss_before"]), "after": (values["after"], labels, pc.meta["loss_after"])}
        blocks = {self.manifest["parameter_map"][-1]["layer"]: ("Linear", values["codes"].reshape(-1), values["bias"])}
        return support.make_log(self.case.identity, pc.step_loss, evaluations, blocks, quantization=quantization)

    def test_the_result_file(self):
        stored, fp32, int8_path, _ = self.result_files()
        loaded = result.load(int8_path)
        self.assertEqual((loaded.data_type, fp32.data_type, loaded.meta["backend"]), ("int8", "fp32", "int8"))
        np.testing.assert_array_equal(loaded.codes["classifier.weight"], stored.codes["classifier.weight"])
        self.assertEqual(loaded.codes["classifier.weight"].dtype, np.int8)
        self.assertEqual(fp32.codes, {})
        self.assertEqual(loaded.meta["quantization"]["input_zero_point"], -128)
        text = result.summary(loaded, int8_path)
        self.assertIn("PC training (the device's int8 arithmetic simulated in numpy)", text)
        self.assertRegex(text, r"int8 weights after training: -?\d+ to \d+, \d+ at a limit; \d+ accumulated gradients were cut off")
        self.assertRegex(text, r"Closest rounding of a loss gradient: \d\.\de-\d\d of a grid step from its boundary \(step \d\)")

    def test_scripts(self):
        path = os.path.join(self.directory, "scripted")
        status, out, err = run_script(
            export_case.main,
            ["--arch", "mobilenet", "--out", path, "--data-type", "int8", "--width", "0.125", "--input-size", "16", "--classes", "4",
             "--train-samples", "24", "--eval-samples", "12", "--steps", "4"],  # fmt: skip
        )
        self.assertEqual((status, err), (0, ""))
        self.assertIn("Quantisation: int8 with the scales in the model", out)
        # By default an int8 case is trained twice: the simulation of the device, and fp32.
        status, out, err = run_script(train_pc.main, ["--case", path])
        self.assertEqual((status, err), (0, ""))
        self.assertIn("PC training (the device's int8 arithmetic simulated in numpy)", out)
        self.assertIn("PC training (numpy)", out)
        self.assertLess(out.index("simulated in numpy"), out.index("PC training (numpy)"))
        self.assertEqual(result.load(os.path.join(path, "pc_int8.npz")).data_type, "int8")
        self.assertEqual(result.load(os.path.join(path, "pc_numpy.npz")).data_type, "fp32")
        only = os.path.join(path, "only.npz")
        status, out, _ = run_script(train_pc.main, ["--case", path, "--backend", "int8", "--out", only])
        self.assertEqual(status, 0)
        self.assertNotIn("PC training (numpy)", out)
        self.assertEqual(result.load(only).data_type, "int8")
        for arguments, message in (
            (["--case", path, "--out", only], "name one with --backend"),
            (["--case", path, "--backend", "int8", "--sensitivity"], "--backend numpy only"),
            (["--case", os.path.join(self.directory, "fp32"), "--backend", "int8"], "this case is fp32"),
        ):
            if "fp32" in arguments[1] and not os.path.isdir(arguments[1]):
                case.export_case(arguments[1], self.config, {"steps": 6}, train_count=24, eval_count=12)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as usage:
                train_pc.main(arguments)
            self.assertIn(message, usage.getvalue())

    def test_comparison(self):
        pc, fp32, int8_path, fp32_path = self.result_files()
        report = comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(pc)), initial_state=self.case.state, reference=fp32)
        self.assertTrue(report.passed, report.failures)
        self.assertEqual(report.data_type, "int8")
        rows = {row.name: row for row in report.rows}
        self.assertEqual(list(rows)[-2:], ["classifier.weight (int8)", "classifier.bias"])
        self.assertEqual((rows["classifier.weight (int8)"].max_abs, rows["classifier.weight (int8)"].limit), (0.0, 0.0))
        text = comparison.format_report(report)
        self.assertIn("PC: int8 backend.", text)
        self.assertIn("int8 weights must be identical", text)
        self.assertIn("the closest rounding of a loss gradient in the simulation was", text)
        self.assertIn("int8 on the device beside the fp32 training of the same model on the PC (numpy backend; not part of the verdict)", text)
        self.assertRegex(text, r"correct after training +%d +%d\n" % (fp32.meta["correct_after"], pc.meta["correct_after"]))
        self.assertIn("mean loss of the last 6 steps", text)
        self.assertEqual(report.reference["phases"]["after"][:2], (fp32.meta["correct_after"], pc.meta["correct_after"]))
        different = int(np.sum(np.argmax(fp32.outputs_after, axis=1) != np.argmax(pc.outputs_after, axis=1)))
        self.assertEqual(report.reference["phases"]["after"][4], different)
        # Without a reference there is no such section, and nothing else changes.
        alone = comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(pc)))
        self.assertTrue(alone.passed)
        self.assertNotIn("beside the fp32 training", comparison.format_report(alone))

        # One int8 weight one step apart: no tolerance covers that.
        def one_code(values):
            values["codes"][1, 2] += 1

        failed = comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(pc, one_code)), comparison.Tolerances(1.0, 1.0, 1.0, 1.0))
        self.assertFalse(failed.passed)
        self.assertEqual([row.name for row in failed.rows if not row.ok], ["classifier.weight (int8)"])
        self.assertEqual(rows["classifier.weight (int8)"].where, "")
        self.assertEqual([row.where for row in failed.rows if not row.ok], ["index 1,2"])
        text = comparison.format_report(failed)
        self.assertIn(f"1 of {pc.codes['classifier.weight'].size} int8 values of classifier.weight differ", text)
        self.assertIn("An int8 training is not continuous", text)
        self.assertNotIn("--sensitivity", text)

        # The bias and the outputs keep the tolerances of every case.
        def bias(values):
            values["bias"][0] += 0.01

        self.assertEqual([row.name for row in comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(pc, bias))).rows if not row.ok], ["classifier.bias"])

        # What cannot be compared.
        log = device_log.parse_log(self.log_text(pc))
        with self.assertRaisesRegex(comparison.CompareError, "the device trained in int8, the PC result is an fp32 training"):
            comparison.compare(self.manifest, fp32, log)
        for key, value in (("gradient_scale", 1.0 / 128.0), ("input_scale", 1.0 / 256.0), ("input_zero_point", 0)):
            quantization = {name: pc.meta["quantization"][name] for name in ("input_scale", "input_zero_point", "gradient_scale")}
            quantization[key] = value
            with self.assertRaisesRegex(comparison.CompareError, key.replace("_", " ")):
                comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(pc, quantization=quantization)))
        with self.assertRaisesRegex(comparison.CompareError, "reference must be an fp32 training"):
            comparison.compare(self.manifest, pc, log, reference=pc)
        other = self.export("other", {"steps": 5})
        run = numpy_backend.train(other.config, other.state, other.data, other.packed.recipe, other.packed.order)
        foreign = result.save(os.path.join(other.directory, "pc_numpy.npz"), other, run, "numpy", {})
        with self.assertRaisesRegex(comparison.CompareError, "trained on another case"):
            comparison.compare(self.manifest, pc, log, reference=foreign)

        # The script: the int8 result and the fp32 result of the case directory are its defaults.
        log_path = os.path.join(self.path, "device.log")
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write(self.log_text(pc))
        status, out, err = run_script(compare.main, ["--case", self.path])
        self.assertEqual((status, err), (0, ""))
        self.assertIn(f"PC result: {int8_path}\nfp32 reference: {fp32_path}\nDevice log: {log_path}\n", out)
        self.assertIn("Verdict: PASS", out)
        status, _, err = run_script(compare.main, ["--case", self.path, "--pc", fp32_path])
        self.assertEqual(status, 2)
        self.assertIn("the device trained in int8", err)
        os.rename(fp32_path, fp32_path + ".away")
        status, out, _ = run_script(compare.main, ["--case", self.path])
        self.assertEqual(status, 0)
        self.assertNotIn("fp32 reference", out)
        status, out, _ = run_script(compare.main, ["--case", self.path, "--fp32", fp32_path + ".away"])
        self.assertEqual(status, 0)
        self.assertIn("beside the fp32 training", out)
        os.rename(fp32_path + ".away", fp32_path)
        # An fp32 case has no reference, and its PC result is not an int8 simulation.
        floating = os.path.join(self.directory, "fp32_compare")
        manifest = case.export_case(floating, self.config, {"steps": 6}, train_count=24, eval_count=12)
        status, _, err = run_script(compare.main, ["--case", floating, "--fp32", fp32_path])
        self.assertEqual(status, 2)
        self.assertIn("--fp32 belongs to an int8 case", err)
        floating_case = case.load_case(floating)
        floating_run = numpy_backend.train(self.config, floating_case.state, floating_case.data, floating_case.packed.recipe, floating_case.packed.order)
        floating_pc = result.save(os.path.join(floating, "pc_numpy.npz"), floating_case, floating_run, "numpy", {})
        blocks = {manifest["parameter_map"][-1]["layer"]: ("Linear", floating_pc.state["classifier.weight"].ravel(), floating_pc.state["classifier.bias"])}
        evaluations = {
            "before": (floating_pc.outputs_before, floating_pc.eval_labels, floating_pc.meta["loss_before"]),
            "after": (floating_pc.outputs_after, floating_pc.eval_labels, floating_pc.meta["loss_after"]),
        }
        floating_log = device_log.parse_log(support.make_log(floating_case.identity, floating_pc.step_loss, evaluations, blocks))
        self.assertTrue(comparison.compare(manifest, floating_pc, floating_log).passed)
        with self.assertRaisesRegex(comparison.CompareError, "fp32 reference belongs to an int8 case"):
            comparison.compare(manifest, floating_pc, floating_log, reference=floating_pc)


if __name__ == "__main__":
    unittest.main()
