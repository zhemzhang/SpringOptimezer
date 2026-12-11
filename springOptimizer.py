import torch
import math
from torch.optim import Optimizer

class SpringOptimizer(Optimizer):
    def __init__(
        self,
        params,
        lr,
        d=2.11,
        beta=0.05,
        weight_decay=8e-6
    ):

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            d=d,
            alpha_hat=math.exp(-(d*beta)),
            beta=beta,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            d = group["d"]
            alpha_hat = group["alpha_hat"]
            beta = group["beta"]

            alpha = math.exp(-(d * lr))

            for p in group["params"]:
                if p.grad is None:
                    continue

                p.mul_(1 - lr * weight_decay) # weight decay

                v_goal = -p.grad

                state = self.state[p]

                if len(state) == 0:
                    state["v"] = torch.zeros_like(p, requires_grad=False)
                    state["a"] = torch.zeros_like(p, requires_grad=False)

                A = state["v"] - v_goal
                B = state["a"] + A * d

                state["v"] = alpha_hat * (A + B * beta) + v_goal
                state["a"] = alpha_hat * (state["a"] - B * d * beta)

                p.add_(alpha*(((-B)/(d*d)) + ((-A - B*lr)/d)) + (B/(d*d)) + A/d + v_goal * lr)

        return loss

