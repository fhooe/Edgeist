"""The parser of the device log and the comparison, on logs written here from Python data.

``support.make_log`` writes the log format from its description, so these tests need no compiled
device program. They cover what the comparison must notice: values outside of the tolerances,
runs of different cases, damaged or incomplete captures, a device that did not train."""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import case, comparison, device_log, numpy_backend, result  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import compare  # noqa: E402
from test_case import run_script  # noqa: E402


class LogParserTest(unittest.TestCase):
    identity = {"model": "11111111", "trainable": "22222222", "dataset": "33333333", "recipe": "44444444"}

    def small_log(self, **arguments):
        outputs = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -3.0]], dtype=np.float32)
        evaluations = {"before": (outputs, [2, 1], 1.25), "after": (outputs + 1, [2, 1], 0.5)}
        parameters = {1: ("Linear", np.arange(40, dtype=np.float32), np.array([-1.0, 1.0e-3], dtype=np.float32))}
        return support.make_log(self.identity, [2.0, 1.0, 0.5], evaluations, parameters, **arguments)

    def test_fields(self):
        self.assertEqual(device_log.parse_fields("@tc step index=3 loss=1.0e+00 loss_bits=3f800000\r\n"), ("step", {"index": "3", "loss": "1.0e+00", "loss_bits": "3f800000"}))
        self.assertEqual(device_log.parse_fields("@tc training status=compiled_out"), ("training", {"status": "compiled_out"}))
        self.assertEqual(
            device_log.parse_fields("@tc error code=OutOfMemory message=scratch arena exhausted: a=b"),
            ("error", {"code": "OutOfMemory", "message": "scratch arena exhausted: a=b"}),
        )
        self.assertEqual(device_log.parse_fields("Edgeist 2.0.0 on NUCLEO-H563ZI"), ("", {}))
        self.assertEqual(device_log.parse_fields("@tc begin"), ("begin", {}))
        self.assertEqual(float(device_log.bits_to_float("3f800000")), 1.0)
        self.assertEqual(float(device_log.bits_to_float("c0200000")), -2.5)

    def test_a_complete_run(self):
        log = device_log.parse_log(self.small_log())
        self.assertEqual((log.training, log.status, log.error), ("enabled", "ok", None))
        self.assertEqual(log.recipe["crc"], "44444444")
        self.assertEqual(log.model["fingerprint"], "11111111")
        np.testing.assert_array_equal(log.step_loss, np.array([2.0, 1.0, 0.5], dtype=np.float32))
        before = log.evaluations["before"]
        self.assertEqual((before.correct, before.total, float(before.loss)), (1, 2, 1.25))
        np.testing.assert_array_equal(before.outputs, [[0.5, -1.0, 2.0], [1.5, 0.25, -3.0]])
        np.testing.assert_array_equal(before.labels, [2, 1])
        np.testing.assert_array_equal(before.predicted, [2, 0])
        parameters = log.parameters[1]
        self.assertEqual((parameters.kind, parameters.weights, parameters.bias), ("Linear", 40, 2))
        self.assertEqual(parameters.encoding, "float32")
        np.testing.assert_array_equal(parameters.weight_values, np.arange(40, dtype=np.float32))
        np.testing.assert_array_equal(parameters.bias_values, np.array([-1.0, 1.0e-3], dtype=np.float32))
        self.assertEqual(log.quantization, {})

    def test_int8_weights_and_the_quantisation_line(self):
        outputs = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)
        codes = np.arange(-20, 20, dtype=np.int8)
        text = support.make_log(
            self.identity,
            [1.0],
            {"before": (outputs, [2], 1.0), "after": (outputs, [2], 0.5)},
            {1: ("Linear", codes, np.array([0.25, -0.5], dtype=np.float32))},
            quantization={"input_scale": 1.0 / 255.0, "input_zero_point": -128, "gradient_scale": 1.0 / 64.0},
        )
        log = device_log.parse_log(text)
        self.assertEqual((log.recipe["training_data_type"], log.recipe["inference_data_type"]), ("int8", "int8"))
        self.assertEqual(log.quantization, {"input_scale": np.float32(1.0 / 255.0), "input_zero_point": -128, "gradient_scale": np.float32(1.0 / 64.0)})
        parameters = log.parameters[1]
        self.assertEqual((parameters.encoding, parameters.weights, parameters.bias), ("int8", 40, 2))
        self.assertEqual(parameters.weight_values.dtype, np.int8)
        np.testing.assert_array_equal(parameters.weight_values, codes)
        np.testing.assert_array_equal(parameters.bias_values, np.array([0.25, -0.5], dtype=np.float32))
        # Sizes that do not fit the encoding, and an encoding that is not known.
        for old, new, message in (
            ("bytes=48 encoding=int8", "bytes=168 encoding=int8", "do not belong together"),
            ("encoding=int8", "encoding=int16", "does not read"),
        ):
            lines = [line.replace(old, new) for line in text.splitlines()[:-1]]
            with self.assertRaisesRegex(device_log.LogError, message):
                device_log.parse_log(support.finish_log(lines))

    def test_captures_as_a_serial_terminal_stores_them(self):
        text = self.small_log()
        # Other output of the firmware around and between the lines, CR LF line ends, a prefix per line.
        noisy = "Edgeist 2.0.0 on NUCLEO-H563ZI\r\n" + text.replace("\n", "\r\nNetwork: link up\r\n", 3).replace("\n", "\r\n") + "Edgeist: done\r\n"
        self.assertEqual(device_log.parse_log(noisy).step_loss.shape, (3,))
        stamped = "".join(f"[12:00:{index:02d}] {line}\n" for index, line in enumerate(text.splitlines()))
        self.assertEqual(device_log.parse_log(stamped).evaluations["after"].total, 2)
        # After a reset the capture holds an unfinished run and then a complete one: the complete one counts.
        unfinished = "\n".join(text.splitlines()[:5]) + "\n"
        self.assertEqual(device_log.parse_log(unfinished + text).lines, len(text.splitlines()))
        other = support.make_log(self.identity, [9.0], {"before": (np.zeros((1, 3)), [0], 1.0), "after": (np.zeros((1, 3)), [0], 1.0)})
        self.assertEqual(float(device_log.parse_log(other + text).step_loss[0]), 2.0)  # the last complete run

    def test_damaged_and_incomplete_captures(self):
        text = self.small_log()
        lines = text.splitlines()
        with self.assertRaisesRegex(device_log.LogError, "no complete run"):
            device_log.parse_log("\n".join(lines[:-1]))  # stopped before the end line
        with self.assertRaisesRegex(device_log.LogError, "no complete run"):
            device_log.parse_log("\n".join(lines[1:]))  # started after the begin line
        with self.assertRaisesRegex(device_log.LogError, "no complete run"):
            device_log.parse_log("nothing of interest\n")
        with self.assertRaisesRegex(device_log.LogError, "damaged"):
            device_log.parse_log("\n".join(lines[:6] + lines[7:]))  # a line lost
        with self.assertRaisesRegex(device_log.LogError, "damaged"):
            device_log.parse_log(text.replace("bits=3f000000", "bits=3f000001", 1))  # a character changed
        with self.assertRaisesRegex(device_log.LogError, "format"):
            device_log.parse_log(support.finish_log(["@tc begin format=2 training=enabled"]))
        # Consistent checksum, but a step is missing: the log itself is wrong.
        with self.assertRaisesRegex(device_log.LogError, "every step"):
            device_log.parse_log(support.finish_log(["@tc begin format=1 training=enabled", "@tc step index=1 " + support.real("loss", 1.0)]))

    def test_lines_of_another_format_version_are_reported(self):
        begin = "@tc begin format=1 training=enabled"
        for line, message in (
            ("@tc step loss_bits=3f800000", "lacks a field"),  # no index
            ("@tc step index=zero loss_bits=3f800000", "cannot read"),
            ("@tc eval phase=before correct=1 total=1", "lacks a field"),  # no loss
            ("@tc p layer=1 offset=0 hex=zz", "cannot read"),
        ):
            with self.assertRaisesRegex(device_log.LogError, message):
                device_log.parse_log(support.finish_log([begin, line]))

    def test_a_failed_run(self):
        text = support.finish_log(
            ["@tc begin format=1 training=enabled", "@tc error code=OutOfMemory message=the arena is too small for this case"], "failed"
        )
        log = device_log.parse_log(text)
        self.assertEqual((log.status, log.error), ("failed", "OutOfMemory: the arena is too small for this case"))


class ComparisonTest(unittest.TestCase):
    """A real PC result (numpy backend) against logs derived from it."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="train_compare_test_")
        cls.path = os.path.join(cls.directory, "case")
        cls.config = support.tiny_config("gru")
        cls.manifest = case.export_case(cls.path, cls.config, {"steps": 8}, train_count=24, eval_count=12)
        cls.case = case.load_case(cls.path)
        run = numpy_backend.train(cls.config, cls.case.state, cls.case.data, cls.case.packed.recipe, cls.case.packed.order)
        cls.pc_path = os.path.join(cls.path, "pc_numpy.npz")
        cls.pc = result.save(cls.pc_path, cls.case, run, "numpy", {})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, True)

    def log_text(self, change=None, identity=None, training="enabled", **arguments):
        """The device log of a device that computed exactly the PC values, after ``change(values)``."""
        pc = self.pc
        values = {
            "step_loss": pc.step_loss.copy(),
            "before": pc.outputs_before.copy(),
            "after": pc.outputs_after.copy(),
            "loss_before": pc.meta["loss_before"],
            "loss_after": pc.meta["loss_after"],
            "state": {name: value.copy() for name, value in pc.state.items()},
        }
        if change is not None:
            change(values)
        labels = pc.eval_labels
        evaluations = {"before": (values["before"], labels, values["loss_before"]), "after": (values["after"], labels, values["loss_after"])}
        blocks = {}
        for entry in self.manifest["parameter_map"]:
            blocks[entry["layer"]] = (
                entry["kind"],
                np.concatenate([values["state"][name].ravel() for name in entry["weights"]]),
                np.concatenate([values["state"][name].ravel() for name in entry["bias"]]),
            )
        return support.make_log(identity or self.case.identity, values["step_loss"], evaluations, blocks, training, **arguments)

    def compare(self, text, **arguments):
        return comparison.compare(self.manifest, self.pc, device_log.parse_log(text), initial_state=self.case.state, **arguments)

    def test_equal_values_pass(self):
        report = self.compare(self.log_text())
        self.assertTrue(report.passed, report.failures)
        self.assertEqual(report.steps, 8)
        self.assertEqual([row.name for row in report.rows][:5], ["loss per step", "evaluation loss before training", "outputs before training", "evaluation loss after training", "outputs after training"])
        self.assertEqual([row.name for row in report.rows][5:], self.pc.meta["trained_parameters"])
        self.assertTrue(all(row.max_abs <= 1e-7 for row in report.rows))
        text = comparison.format_report(report)
        self.assertIn("Verdict: PASS", text)
        self.assertIn("rnn.weight_hh_l0", text)
        self.assertIn("correct after training", text)

    def test_differences_within_the_tolerances_pass(self):
        def rounding(values):
            rng = np.random.default_rng(0)
            for key in ("step_loss", "before", "after"):
                values[key] *= (1 + 2e-6 * rng.standard_normal(values[key].shape)).astype(np.float32)
            for value in values["state"].values():
                value *= (1 + 2e-6 * rng.standard_normal(value.shape)).astype(np.float32)

        report = self.compare(self.log_text(rounding))
        self.assertTrue(report.passed, report.failures)
        self.assertGreater(max(row.max_abs for row in report.rows), 0.0)
        weights = next(row for row in report.rows if row.name == "rnn.weight_ih_l0")
        self.assertIsNotNone(weights.relative_to_update)
        self.assertLess(weights.relative_to_update, 1e-3)

    def test_each_quantity_is_checked(self):
        def step(values):
            values["step_loss"][5] *= 1.01

        def outputs(values):
            values["after"][3, 1] += 0.01

        def parameter(values):
            values["state"]["rnn.bias_hh_l0"][7] += 0.01

        def evaluation_loss(values):
            values["loss_before"] *= 1.01

        def not_finite(values):
            values["step_loss"][2] = np.nan

        for change, name, where, first_failed in (
            (step, "loss per step", "step 5", 5),
            (outputs, "outputs after training", "sample 3, output 1", None),
            (parameter, "rnn.bias_hh_l0", "index 7", None),
            (evaluation_loss, "evaluation loss before training", "", None),
            (not_finite, "loss per step", None, 2),
        ):
            with self.subTest(name=name):
                report = self.compare(self.log_text(change))
                self.assertFalse(report.passed)
                failed = [row for row in report.rows if not row.ok]
                self.assertEqual([row.name for row in failed], [name])
                if where is not None:
                    self.assertEqual(failed[0].where, where)
                # The report names the first step outside its tolerance, and where to look further.
                self.assertEqual(failed[0].first_failed, first_failed)
                text = comparison.format_report(report)
                self.assertIn("Verdict: FAIL", text)
                self.assertEqual(f"the first step outside its tolerance is step {first_failed} of {report.steps}" in text, first_failed is not None)
                self.assertIn("train_pc.py --sensitivity", text)
        # The same differences pass with tolerances to match.
        loose = comparison.Tolerances(loss_abs=0.1, loss_rel=0.1, value_abs=0.1, value_rel=0.1)
        self.assertTrue(self.compare(self.log_text(outputs), tolerances=loose).passed)
        # Equal float32 values pass with no tolerance at all (the evaluation loss is a float64 value on the PC).
        exact = comparison.Tolerances(loss_abs=1e-6, loss_rel=0.0, value_abs=0.0, value_rel=0.0)
        self.assertTrue(self.compare(self.log_text(), tolerances=exact).passed)

    def test_different_predictions_must_be_ties(self):
        sample = int(np.argmax(np.sort(self.pc.outputs_after, axis=1)[:, -1] - np.sort(self.pc.outputs_after, axis=1)[:, -2]))

        def flip_clear_decision(values):
            row = values["after"][sample]
            row[int(np.argmin(row))] = row.max() + 1.0  # another class wins by a wide margin

        report = self.compare(self.log_text(flip_clear_decision))
        self.assertFalse(report.passed)
        self.assertTrue(any("classified differently" in failure for failure in report.failures))
        self.assertEqual(report.evaluation["after"][4:], (1, 0))

        # A real tie on the PC: the device may decide it the other way.
        pc = result.load(self.pc_path)
        first, second = np.argsort(pc.outputs_after[sample])[-2:]
        pc.outputs_after[sample, first] = pc.outputs_after[sample, second] - np.float32(1e-6)

        def tie_goes_the_other_way(values):
            values["after"][:] = pc.outputs_after
            values["after"][sample, first] = pc.outputs_after[sample, second] + np.float32(1e-6)

        report = comparison.compare(self.manifest, pc, device_log.parse_log(self.log_text(tie_goes_the_other_way)))
        self.assertTrue(report.passed, report.failures)
        self.assertEqual(report.evaluation["after"][4:], (1, 1))
        self.assertIn("1 of them ties", comparison.format_report(report))

    def test_runs_of_different_cases_are_not_compared(self):
        for key, name in (("model", "model image"), ("trainable", "initial weights"), ("dataset", "data set"), ("recipe", "recipe")):
            identity = dict(self.case.identity, **{key: "00000000"})
            with self.assertRaisesRegex(comparison.CompareError, "same case.*" + name):
                self.compare(self.log_text(identity=identity))

    def test_structural_mismatches(self):
        def fewer_steps(values):
            values["step_loss"] = values["step_loss"][:-1]

        with self.assertRaisesRegex(comparison.CompareError, "8 steps.*7"):
            self.compare(self.log_text(fewer_steps))

        def fewer_samples(values):
            values["after"] = values["after"][:-1]

        with self.assertRaises((comparison.CompareError, ValueError, IndexError)):
            self.compare(self.log_text(fewer_samples))
        # Only the classifier in the log, although the recipe trains the recurrent layer as well.
        text = self.log_text()
        head_only = [line for line in text.splitlines()[:-1] if " layer=0 " not in line]
        with self.assertRaisesRegex(comparison.CompareError, "different parameters"):
            self.compare(support.finish_log(head_only))
        failed = support.finish_log(["@tc begin format=1 training=enabled", "@tc error code=OutOfMemory message=scratch arena exhausted"], "failed")
        with self.assertRaisesRegex(comparison.CompareError, "device run failed: OutOfMemory: scratch arena exhausted"):
            self.compare(failed)

    def test_logs_without_lists(self):
        """--no-outputs and --no-parameters: what is not in the log is not compared, and the report says so."""
        report = self.compare(self.log_text(with_outputs=False, with_values=False))
        self.assertTrue(report.passed, report.failures)
        self.assertEqual([row.name for row in report.rows], ["loss per step", "evaluation loss before training", "evaluation loss after training"])
        self.assertEqual(len(report.notes), 4)  # outputs before, outputs after, and the two layers
        self.assertIn("--no-parameters", " ".join(report.notes))
        self.assertIn("Note: the log holds no model outputs before training", comparison.format_report(report))

        # Without the outputs the number of correct samples is all there is to compare.
        log = device_log.parse_log(self.log_text(with_outputs=False))
        log.evaluations["after"].correct += 1
        report = comparison.compare(self.manifest, self.pc, log)
        self.assertFalse(report.passed)
        self.assertIn("number of correct samples after training differs", report.failures[0])

    def test_inference_only_device(self):
        text = self.log_text(training="compiled_out")
        report = self.compare(text)
        self.assertFalse(report.passed)
        self.assertIn("did not train", report.failures[0])
        self.assertNotIn("--sensitivity", comparison.format_report(report))  # no training, no such hint
        accepted = self.compare(text, inference_only=True)
        self.assertTrue(accepted.passed, accepted.failures)
        self.assertEqual([row.name for row in accepted.rows], ["evaluation loss before training", "outputs before training"])
        self.assertEqual(list(accepted.evaluation), ["before"])
        self.assertIn("without training support", comparison.format_report(accepted))

        def wrong(values):
            values["before"][0, 0] += 1.0

        self.assertFalse(self.compare(self.log_text(wrong, training="compiled_out"), inference_only=True).passed)

    def test_script(self):
        log_path = os.path.join(self.path, "device.log")
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write(self.log_text())
        status, out, err = run_script(compare.main, ["--case", self.path])
        self.assertEqual((status, err), (0, ""))
        self.assertIn("Verdict: PASS", out)
        self.assertIn("Loss per step", out)

        def off(values):
            values["step_loss"][0] += 0.5

        other = os.path.join(self.directory, "other.log")
        with open(other, "w", encoding="utf-8") as handle:
            handle.write(self.log_text(off))
        status, out, _ = run_script(compare.main, ["--case", self.path, "--device", other, "--all-steps"])
        self.assertEqual(status, 1)
        self.assertIn("Verdict: FAIL", out)
        status, out, _ = run_script(compare.main, ["--case", self.path, "--device", other, "--loss-abs", "1.0"])
        self.assertEqual(status, 0)
        status, out, err = run_script(compare.main, ["--case", self.path, "--device", os.path.join(self.directory, "missing.log")])
        self.assertEqual((status, out), (2, ""))
        self.assertIn("error:", err)
        with open(other, "w", encoding="utf-8") as handle:
            handle.write(self.log_text()[:-40])
        status, _, err = run_script(compare.main, ["--case", self.path, "--device", other])
        self.assertEqual(status, 2)
        self.assertIn("no complete run", err)
        # A result file that is not one, or lacks what the comparison needs.
        stale = os.path.join(self.directory, "stale.npz")
        np.savez(stale, meta=np.array('{"format": "edgeist-train-compare-result", "version": 1, "backend": "numpy"}'))
        status, _, err = run_script(compare.main, ["--case", self.path, "--pc", stale])
        self.assertEqual(status, 2)
        self.assertIn("is incomplete", err)
        np.savez(stale, values=np.zeros(3))
        status, _, err = run_script(compare.main, ["--case", self.path, "--pc", stale])
        self.assertEqual(status, 2)
        self.assertIn("not a PC result file", err)


if __name__ == "__main__":
    unittest.main()
