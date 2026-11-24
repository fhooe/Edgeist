"""The numpy training reference: gradients against finite differences, forward against the exporter's
reference executor, losses and optimizers against formulas written out by hand, and whole training runs."""

import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import arch, dataset, numpy_backend, recipe  # noqa: E402
from nmcm_common.executor import run_graph  # noqa: E402

LOSSES = ("softmax_cross_entropy", "mse", "sigmoid_bce")


def perturbed_state(config, rng, amount=0.3):
    """Initial weights moved away from their small start values, so that every gate is active."""
    state = arch.init_state(config)
    return {
        name: value if name.endswith("running_var") else (value + amount * rng.standard_normal(value.shape)).astype(np.float32)
        for name, value in state.items()
    }


def total_loss(model, prepared, targets):
    return float(numpy_backend.loss_and_gradient(model.recipe.loss, model.outputs(prepared), targets)[0].sum())


def numerical_gradient(model, prepared, targets, name, index, step=1.0e-6):
    values = model.params[name]
    original = values[index]
    values[index] = original + step
    above = total_loss(model, prepared, targets)
    values[index] = original - step
    below = total_loss(model, prepared, targets)
    values[index] = original
    return (above - below) / (2.0 * step)


class LossTest(unittest.TestCase):
    def test_values_follow_the_runtime_formulas(self):
        outputs = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])
        targets = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        # softmax cross entropy: -sum_i t_i log_softmax(z)_i
        expected = [-(z[np.argmax(t)] - np.log(np.sum(np.exp(z)))) for z, t in zip(outputs, targets)]
        np.testing.assert_allclose(numpy_backend.loss_and_gradient("softmax_cross_entropy", outputs, targets)[0], expected, rtol=1e-12)
        # mse: mean over the outputs of (z - t)^2
        np.testing.assert_allclose(
            numpy_backend.loss_and_gradient("mse", outputs, targets)[0], np.mean((outputs - targets) ** 2, axis=1), rtol=1e-12
        )
        # sigmoid bce: mean over the outputs of -(t log s + (1 - t) log(1 - s)), s = sigmoid(z)
        s = 1.0 / (1.0 + np.exp(-outputs))
        expected = np.mean(-(targets * np.log(s) + (1 - targets) * np.log(1 - s)), axis=1)
        np.testing.assert_allclose(numpy_backend.loss_and_gradient("sigmoid_bce", outputs, targets)[0], expected, rtol=1e-12)
        with self.assertRaises(ValueError):
            numpy_backend.loss_and_gradient("hinge", outputs, targets)

    def test_gradients_are_the_derivatives_of_the_values(self):
        rng = np.random.default_rng(1)
        outputs = rng.standard_normal((3, 4))
        targets = np.eye(4)[[0, 3, 1]]
        for loss in LOSSES:
            _, gradient = numpy_backend.loss_and_gradient(loss, outputs, targets)
            for index in np.ndindex(outputs.shape):
                moved = outputs.copy()
                moved[index] += 1e-6
                above = numpy_backend.loss_and_gradient(loss, moved, targets)[0].sum()
                moved[index] -= 2e-6
                below = numpy_backend.loss_and_gradient(loss, moved, targets)[0].sum()
                self.assertAlmostEqual((above - below) / 2e-6, gradient[index], places=7, msg=loss)

    def test_large_logits_do_not_overflow(self):
        outputs = np.array([[800.0, -800.0, 0.0]], dtype=np.float32)
        targets = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
        for loss in LOSSES:
            values, gradient = numpy_backend.loss_and_gradient(loss, outputs, targets)
            self.assertTrue(np.all(np.isfinite(values)) and np.all(np.isfinite(gradient)), loss)


class GradientTest(unittest.TestCase):
    def check_against_finite_differences(self, config, overrides, samples=4, per_tensor=8):
        rng = np.random.default_rng(7)
        plan = recipe.make(config, overrides)
        model = numpy_backend.make_model(config, perturbed_state(config, rng), plan, np.float64)
        inputs = model.prepare(rng.standard_normal((samples,) + config.input_shape))
        targets = np.eye(config.classes)[rng.integers(0, config.classes, samples)]
        losses, gradients = model.gradients(inputs, targets)
        self.assertAlmostEqual(float(losses.sum()), total_loss(model, inputs, targets), places=12)
        self.assertEqual(sorted(gradients), sorted(model.trained))
        for name in model.trained:
            self.assertEqual(gradients[name].shape, model.params[name].shape)
            for _ in range(per_tensor):
                index = tuple(int(rng.integers(0, size)) for size in model.params[name].shape)
                numeric = numerical_gradient(model, inputs, targets, name, index)
                analytic = float(gradients[name][index])
                self.assertLessEqual(
                    abs(numeric - analytic), 1e-7 + 1e-5 * max(abs(numeric), abs(analytic)), f"{config.arch} {name}{index}"
                )

    def test_full_bptt_of_lstm_and_gru(self):
        for name in ("lstm", "gru"):
            for loss in LOSSES:
                with self.subTest(arch=name, loss=loss):
                    self.check_against_finite_differences(support.tiny_config(name), {"loss": loss})

    def test_a_window_longer_than_the_sequence_is_full_bptt(self):
        self.check_against_finite_differences(support.tiny_config("gru"), {"bptt_window": 100})

    def test_classifier_on_frozen_features(self):
        for name, overrides in (("mobilenet", {}), ("lstm", {"mode": "last_layer", "bptt_window": 0})):
            for loss in LOSSES:
                with self.subTest(arch=name, loss=loss):
                    config = support.tiny_config(name)
                    self.check_against_finite_differences(config, dict(overrides, loss=loss), samples=3)

    def test_truncated_bptt_stops_at_the_window(self):
        """With window K the gradient is that of the last K steps with the state before them held constant."""
        rng = np.random.default_rng(3)
        sig = numpy_backend.sigmoid
        for name in ("lstm", "gru"):
            config = support.tiny_config(name)
            steps, hidden = config.seq_len, config.hidden_size
            state = perturbed_state(config, rng)
            inputs = rng.standard_normal((3,) + config.input_shape)
            targets = np.eye(config.classes)[rng.integers(0, config.classes, 3)]
            for window in (1, 2, steps - 1):
                model = numpy_backend.make_model(config, state, recipe.make(config, {"bptt_window": window}), np.float64)
                _, gradients = model.gradients(inputs, targets)
                # The state after the first steps, computed once with the unchanged weights.
                states, cache = numpy_backend.RecurrentClassifier.run_layer(config, model.params, 0, inputs[:, : steps - window])
                h_start = states[-1].copy()
                c_start = None
                if name == "lstm":
                    _, c_prev, i, f, g, _, _ = cache[-1]
                    c_start = f * c_prev + i * g

                def loss_of_the_last_steps():
                    params = model.params
                    h, c = h_start, c_start
                    for step in range(steps - window, steps):
                        a_in = inputs[:, step] @ params["rnn.weight_ih_l0"].T + params["rnn.bias_ih_l0"]
                        a_st = h @ params["rnn.weight_hh_l0"].T + params["rnn.bias_hh_l0"]
                        if name == "lstm":
                            a = a_in + a_st
                            c = sig(a[:, hidden : 2 * hidden]) * c + sig(a[:, :hidden]) * np.tanh(a[:, 2 * hidden : 3 * hidden])
                            h = sig(a[:, 3 * hidden :]) * np.tanh(c)
                        else:
                            r = sig(a_in[:, :hidden] + a_st[:, :hidden])
                            z = sig(a_in[:, hidden : 2 * hidden] + a_st[:, hidden : 2 * hidden])
                            n = np.tanh(a_in[:, 2 * hidden :] + r * a_st[:, 2 * hidden :])
                            h = (1 - z) * n + z * h
                    outputs = h @ params["classifier.weight"].T + params["classifier.bias"]
                    return float(numpy_backend.loss_and_gradient("softmax_cross_entropy", outputs, targets)[0].sum())

                for tensor in ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "rnn.bias_ih_l0", "rnn.bias_hh_l0"):
                    for _ in range(5):
                        index = tuple(int(rng.integers(0, size)) for size in model.params[tensor].shape)
                        original = model.params[tensor][index]
                        model.params[tensor][index] = original + 1e-6
                        above = loss_of_the_last_steps()
                        model.params[tensor][index] = original - 1e-6
                        below = loss_of_the_last_steps()
                        model.params[tensor][index] = original
                        numeric = (above - below) / 2e-6
                        analytic = float(gradients[tensor][index])
                        self.assertLessEqual(
                            abs(numeric - analytic),
                            1e-7 + 1e-5 * max(abs(numeric), abs(analytic)),
                            f"{name} window {window} {tensor}{index}",
                        )
                # A shorter window gives another gradient than the whole sequence. (Compared on W_ih:
                # the first step contributes nothing to W_hh, because the state before it is zero.)
                full = numpy_backend.make_model(config, state, recipe.make(config, {}), np.float64).gradients(inputs, targets)[1]
                self.assertGreater(float(np.abs(full["rnn.weight_ih_l0"] - gradients["rnn.weight_ih_l0"]).max()), 1e-6)


class ForwardTest(unittest.TestCase):
    def test_outputs_equal_the_reference_executor(self):
        rng = np.random.default_rng(11)
        cases = [
            (support.tiny_config("mobilenet"), {}),
            (support.tiny_config("mobilenet", variant="v2"), {}),
            (support.tiny_config("lstm"), {}),
            (support.tiny_config("gru"), {}),
            (support.tiny_config("gru"), {"mode": "last_layer", "bptt_window": 0}),
        ]
        for config, overrides in cases:
            with self.subTest(arch=arch.describe(config), **overrides):
                state = perturbed_state(config, rng, 0.05)
                inputs = rng.random((5,) + config.input_shape).astype(np.float32)
                expected = run_graph(arch.build_graph(config, state), inputs, np.float32)
                model = numpy_backend.make_model(config, state, recipe.make(config, overrides))
                outputs = model.outputs(model.prepare(inputs))
                self.assertEqual(outputs.dtype, np.float32)
                np.testing.assert_allclose(outputs, expected, rtol=2e-5, atol=2e-6)


class OptimizerTest(unittest.TestCase):
    def run_steps(self, name, gradients, **overrides):
        config = support.tiny_config("gru")
        plan = recipe.make(config, dict(overrides, optimizer=name))
        params = {"p": np.array([1.0, -2.0], dtype=np.float64)}
        optimizer = numpy_backend.Optimizer(plan, params, ["p"])
        for gradient in gradients:
            optimizer.step(params, {"p": np.array(gradient, dtype=np.float64)})
        return params["p"], plan

    def test_sgd(self):
        values, plan = self.run_steps("sgd", [[0.5, -1.0], [2.0, 0.0]], learning_rate=0.25)
        np.testing.assert_allclose(values, [1.0 - 0.25 * 0.5 - 0.25 * 2.0, -2.0 + 0.25], rtol=1e-12)
        self.assertEqual(plan.learning_rate, 0.25)

    def test_momentum_is_pytorch_sgd_with_momentum(self):
        gradients = [[0.5, -1.0], [2.0, 0.25], [-1.0, 0.0]]
        values, plan = self.run_steps("momentum", gradients, learning_rate=0.125, momentum=0.75)
        expected = np.array([1.0, -2.0])
        buffer = np.zeros(2)
        for step, gradient in enumerate(gradients):
            # torch.optim.SGD: buf = g on the first step, then buf = momentum * buf + g; p -= lr * buf
            buffer = np.array(gradient) if step == 0 else plan.momentum * buffer + np.array(gradient)
            expected = expected - plan.learning_rate * buffer
        np.testing.assert_allclose(values, expected, rtol=1e-12)

    def test_adam_is_the_published_algorithm(self):
        gradients = [[0.5, -1.0], [2.0, 0.25], [-1.0, 0.0]]
        values, plan = self.run_steps("adam", gradients, learning_rate=0.01)
        expected = np.array([1.0, -2.0])
        first = np.zeros(2)
        second = np.zeros(2)
        for step, gradient in enumerate(gradients, start=1):
            g = np.array(gradient)
            first = plan.beta1 * first + (1 - plan.beta1) * g
            second = plan.beta2 * second + (1 - plan.beta2) * g * g
            first_hat = first / (1 - plan.beta1**step)
            second_hat = second / (1 - plan.beta2**step)
            expected = expected - plan.learning_rate * first_hat / (np.sqrt(second_hat) + plan.epsilon)
        np.testing.assert_allclose(values, expected, rtol=1e-12)
        # The first step moves every parameter by the learning rate, whatever the size of its gradient.
        one_step, _ = self.run_steps("adam", [[0.5, -1.0]], learning_rate=0.01)
        np.testing.assert_allclose(one_step, [1.0 - 0.01, -2.0 + 0.01], rtol=1e-6)

    def test_gradient_clipping(self):
        gradients = {"a": np.array([3.0, 0.0]), "b": np.array([[4.0]])}
        norm = numpy_backend.clip_gradients(gradients, 0.0)  # off
        self.assertAlmostEqual(norm, 5.0)
        np.testing.assert_array_equal(gradients["a"], [3.0, 0.0])
        numpy_backend.clip_gradients(gradients, 10.0)  # below the limit
        np.testing.assert_array_equal(gradients["b"], [[4.0]])
        # The factor is clip / (norm + 1e-6), the rule of the runtime and of clip_grad_norm_.
        numpy_backend.clip_gradients(gradients, 1.0)
        factor = 1.0 / (5.0 + 1.0e-6)
        np.testing.assert_allclose(gradients["a"], [3.0 * factor, 0.0], rtol=1e-12)
        np.testing.assert_allclose(gradients["b"], [[4.0 * factor]], rtol=1e-12)
        self.assertLess(float(np.sqrt(9.0 + 16.0) * factor), 1.0)
        # A gradient exactly at the limit is scaled as well, by a hair: the factor is below 1.
        single = {"a": np.array([2.0], dtype=np.float32)}
        self.assertEqual(numpy_backend.clip_gradients(single, 2.0), 2.0)
        self.assertEqual(single["a"][0], np.float32(2.0) * (np.float32(2.0) / (np.float32(2.0) + np.float32(1.0e-6))))
        self.assertEqual(single["a"].dtype, np.float32)


class TrainingTest(unittest.TestCase):
    def train(self, config, overrides=None, dtype=np.float32, counts=(32, 16)):
        data = dataset.generate(config, counts[0], counts[1], 0)
        state = arch.init_state(config)
        if not config.is_recurrent:
            state = arch.calibrate_batchnorm(config, state, data.samples_float("train", config.input_shape))
        plan = recipe.make(config, overrides)
        run = numpy_backend.train(config, state, data, plan, recipe.sample_order(plan, data.train_count), dtype)
        return run, state, plan, data

    def test_training_reduces_the_loss_and_changes_only_what_it_trains(self):
        for name, overrides, counts in (
            ("mobilenet", {"steps": 24}, (32, 16)),
            ("lstm", {"steps": 60}, (48, 24)),
            ("gru", {"steps": 60}, (48, 24)),
            ("gru", {"steps": 60, "mode": "last_layer", "bptt_window": 0, "learning_rate": 0.5}, (48, 24)),
        ):
            with self.subTest(arch=name, **overrides):
                config = support.tiny_config(name)
                run, state, plan, data = self.train(config, overrides, counts=counts)
                self.assertEqual(run.step_loss.shape, (plan.steps,))
                self.assertEqual(run.step_loss.dtype, np.float32)
                self.assertLess(run.after.loss, run.before.loss)
                self.assertLess(float(run.step_loss[-4:].mean()), float(run.step_loss[:4].mean()))
                self.assertEqual(run.before.outputs.shape, (data.eval_count, config.classes))
                self.assertEqual(run.trained, recipe.trained_names(plan, config))
                for tensor, value in run.state.items():
                    changed = not np.array_equal(value, state[tensor])
                    self.assertEqual(changed, tensor in run.trained, tensor)

    def test_float32_follows_float64(self):
        for name in ("mobilenet", "lstm", "gru"):
            config = support.tiny_config(name)
            single, _, _, _ = self.train(config, {"steps": 16})
            double, _, _, _ = self.train(config, {"steps": 16}, np.float64)
            np.testing.assert_allclose(single.step_loss, double.step_loss, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(single.after.outputs, double.after.outputs, rtol=1e-3, atol=1e-4)
            for tensor in single.trained:
                np.testing.assert_allclose(single.state[tensor], double.state[tensor], rtol=1e-3, atol=1e-4)

    def test_rounding_sensitivity(self):
        config = support.tiny_config("gru")
        run, state, plan, data = self.train(config, {"steps": 16}, counts=(48, 24))
        order = recipe.sample_order(plan, data.train_count)
        before = {name: value.copy() for name, value in state.items()}
        found = numpy_backend.rounding_sensitivity(config, state, data, plan, order, run, trials=3)
        self.assertEqual((found.tensor, found.trials), ("rnn.weight_ih_l0", 3))
        for name, value in state.items():  # the caller's weights are not touched
            np.testing.assert_array_equal(value, before[name])
        # A short and stable training: one unit in the last place stays rounding.
        self.assertLess(found.loss, 1.0e-5)
        self.assertLess(found.outputs, 1.0e-5)
        self.assertLess(found.parameters, 1.0e-5)
        self.assertLess(found.loss_step, plan.steps)
        # The same seed changes the same elements.
        again = numpy_backend.rounding_sensitivity(config, state, data, plan, order, run, trials=3)
        self.assertEqual(again, found)

        # Head training: an element of the classifier is changed.
        head, state, plan, data = self.train(config, {"steps": 8, "mode": "last_layer", "bptt_window": 0}, counts=(48, 24))
        order = recipe.sample_order(plan, data.train_count)
        self.assertEqual(numpy_backend.rounding_sensitivity(config, state, data, plan, order, head, trials=1).tensor, "classifier.weight")

        # What is reported is the distance to the reference run: against the run of another
        # learning rate it is far from rounding.
        other = recipe.make(config, {"steps": 8, "mode": "last_layer", "bptt_window": 0, "learning_rate": 0.2})
        far = numpy_backend.rounding_sensitivity(config, state, data, other, order, head, trials=1)
        self.assertGreater(far.loss, 1.0e-4)
        self.assertGreater(far.parameters, 1.0e-4)
        self.assertGreater(far.outputs, 1.0e-4)

    def test_the_first_step_is_one_hand_written_sgd_update(self):
        config = support.tiny_config("mobilenet")
        run, state, plan, data = self.train(config, {"steps": 1, "micro_batch_size": 4, "learning_rate": 0.25}, np.float64)
        features = run_graph(arch.build_graph(config, state, with_head=False), data.samples_float("train", config.input_shape)[:4], np.float64)
        weight, bias = state["classifier.weight"].astype(np.float64), state["classifier.bias"].astype(np.float64)
        logits = features @ weight.T + bias
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        targets = data.targets("train")[:4]
        self.assertAlmostEqual(float(run.step_loss[0]), float(np.mean(-np.log(probabilities[targets == 1.0]))), places=6)
        gradient = (probabilities - targets).T @ features / 4.0
        np.testing.assert_allclose(run.state["classifier.weight"], weight - 0.25 * gradient, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(run.state["classifier.bias"], bias - 0.25 * (probabilities - targets).mean(axis=0), rtol=1e-5, atol=1e-7)

    def test_a_diverging_run_is_reported(self):
        config = support.tiny_config("gru")
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the overflow is reported once, as an error of the training
            with self.assertRaisesRegex(numpy_backend.TrainingError, "not finite"):
                self.train(config, {"learning_rate": 1.0e30, "loss": "mse", "steps": 30}, counts=(16, 8))


if __name__ == "__main__":
    unittest.main()
