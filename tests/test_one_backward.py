import unittest

import torch
from torch.nn.functional import cross_entropy

from softresets.one_backward import OneBackwardReset


class OneBackwardTest(unittest.TestCase):
    def test_exact_rule(self):
        x = torch.tensor([[1., 0.]])
        y = torch.tensor([0])
        for scale in (0., .2, 2.):
            model = torch.nn.Linear(2, 2)
            with torch.no_grad():
                model.weight.zero_()
                model.bias.zero_()
            method = OneBackwardReset(model, lr=.1, eta=1.)
            with torch.no_grad():
                model.weight[1, 0] = scale
                model.bias[0] = scale
            method.start_task()
            before = [p.detach().clone() for p in model.parameters()]
            logits = model(x)
            grads = torch.autograd.grad(cross_entropy(logits, y), tuple(model.parameters()))
            calls = []
            model.register_full_backward_hook(lambda *args: calls.append(1))
            pred = method.step(x, y)
            self.assertEqual(len(calls), 1)
            torch.testing.assert_close(pred, logits.detach())
            torch.testing.assert_close(method.strengths, torch.tensor([scale / 2, 0.]))
            for old, g, new in zip(before, grads, model.parameters(), strict=True):
                lam = min(1., max(0., float(torch.dot(g.flatten(), old.flatten()))))
                torch.testing.assert_close(new, old - .1 * g - lam * old)

    def test_cap_and_nonzero_anchor(self):
        model = torch.nn.Linear(1, 2)
        method = OneBackwardReset(model, lr=.1, eta=100.)
        with torch.no_grad():
            model.bias[1] += 5
        x, y = torch.ones(1, 1), torch.tensor([0])
        g = torch.autograd.grad(cross_entropy(model(x), y), model.bias)[0]
        method.step(x, y)
        self.assertEqual(method.strengths[1].item(), 1.)
        torch.testing.assert_close(model.bias, method.initial["bias"] - .1 * g)


if __name__ == "__main__":
    unittest.main()
