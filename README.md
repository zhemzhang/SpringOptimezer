# SpringOptimizer: A Spring-Damper Optimizer for Neural Networks

<div align="center">
  <img src="assets/MergeImages.gif" width="700" alt="SpringOptimizer overview">
</div>

SpringOptimizer is a neural network optimizer inspired by the **Spring-Damper**, a widely used technique in game development for achieving smooth, jitter-free motion control.

## Motivation

### Gradient descent

Given a loss function $L(\theta)$, standard gradient descent updates the parameters according to

$$
\theta_t = \theta_{t-1} - \eta g_t,
\qquad
g_t = \nabla_\theta L(\theta_{t-1})
\qquad (1)
$$

where $\eta>0$ is the learning rate. Rearranging the update gives

$$
\frac{\theta_t-\theta_{t-1}}{\eta}=-g_t
\qquad (2)
$$

If $\eta$ is regarded as the time step, the iteration in formula (2) is the explicit Euler discretization of the following ODE

$$
\dot{\theta}(t)=-g_t=-\nabla_\theta L(\theta(t))
\qquad (3)
$$

which is the gradient flow of $L$. Because formula (3) is a gradient system, the loss satisfies:

$$
\frac{d}{dt} L(\theta(t))
= \nabla L(\theta)\cdot \dot{\theta}
= \nabla L(\theta)\cdot \bigl(-\nabla L(\theta)\bigr)
= -\|\nabla L(\theta)\|^2
\le 0
\qquad (4)
$$

Hence, whenever $\nabla L(\theta)\neq 0$, the loss decreases monotonically along the trajectory, and
the iteration (1) drives $\theta$ towards a local minimum. 

### Basic motion control

Equation (3) shows that the negative gradient $-g$ can be regarded as the velocity $v$ of $\theta$. 
If we also treat the learning rate $\eta$ as the time step $\Delta t$ and replace $\theta$ with the position $x$, then Equation (1) becomes

$$
x_t = x_{t-1} + \Delta t\, v_{t-1} 
\qquad (5)
$$

which is the basic motion-control rule used in games. During game execution, the program obtains input velocity $v_{t-1}$ from the input device (e.g. a gamepad) at
each frame, with the time step $\Delta t$ determined by the frame rate. The object
position is then updated frame by frame using the rule above, enabling real-time motion driven by
player input.

However, there is a critical limitation in updating the position in this way: rapid variations of the input velocity may
produce unstable motion. If a player oscillates the joystick quickly, so that the velocity direction
changes substantially between consecutive frames, the resulting trajectory exhibits noticeable jitter,
as illustrated in Figure 1.

<div align="center">
  <img src="assets/DirectMotionControl.gif" width="550" alt="Direct motion control">
  <p>Figure 1. Direct motion control</p>
</div>

### Spring-damper

In game development, the [**spring-damper**](https://theorangeduck.com/page/spring-roll-call)
is a classic remedy for undesirable abrupt motion. Rather than assigning the input velocity to the object directly, 
the controller treats it as a **goal velocity** $v_{\mathrm{goal}}$ and lets the object's actual velocity approach it through a damped spring. 
Motion control based on the spring-damper is formulated as follows:

$$
\begin{aligned}
x_t &= x_{t-1}+
\alpha
\left(
\frac{-B_t}{d^2}
+\frac{-A_t-B_t\Delta t}{d}
\right)
+\frac{B_t}{d^2}
+\frac{A_t}{d}
+\Delta t\, v_{\mathrm{goal}}\\
v_t &= \alpha(A_t+B_t\Delta t)+v_{\mathrm{goal}}\\ 
a_t &= \alpha(a_{t-1}-B_td\Delta t)
\end{aligned}
\qquad (6)
$$

where $x_t$, $v_t$, and $a_t$ denote the position, velocity, and acceleration at the current time step, respectively. 
$v_{\mathrm{goal}}$ represents the input velocity, and

$$
A_t=v_{t-1}-v_{\mathrm{goal}},\qquad
B_t=a_{t-1}+A_td
$$

where $d$ is the spring damping (decay) rate and $\alpha=e^{-d\Delta t}$ is the exponential decay factor. 
For detailed derivation, please refer to the blog [**Spring-It-On**](https://theorangeduck.com/page/spring-roll-call#controllers).

As shown in Figure 2, Spring-damper effectively eliminates trajectory discontinuities, resulting in smoother motion.

<div align="center">
  <img src="assets/Spring-basedMotionControl.gif" width="550" alt="Spring-based motion control">
  <p>Figure 2. Spring-based motion control</p>
</div>

## SpringOptimizer

Neural network training shares the same core requirement: parameters should be updated smoothly and stably, 
because abrupt changes in the update direction may cause optimization oscillations or even prevent convergence. 
We therefore establish the following analogy between spring–damper motion control and neural-network optimization.

|                    Motion control                    |              Neural-network optimization               |
|:----------------------------------------------------:|:------------------------------------------------------:|
|                     Position $x$                     |               Model parameters $\theta$                |
| Input velocity $v_{\mathrm{goal}}$ (from the player) | Negative gradient $u_t=-g_t$ (from the loss function)  |
|              Frame time step $\Delta t$              |                  Learning rate $\eta$                  |
|          Velocity $v$ and acceleration $a$           |    Optimizer states associated with each parameter     |

Let $u_t=-g_t$ be the descent direction, which plays the role of the goal velocity. Define

$$
A_t=v_{t-1}-u_t,
\qquad
B_t=a_{t-1}+dA_t,
\qquad
\alpha=e^{-d\eta}
$$

Substituting $x\to\theta$, $\Delta t\to\eta$ and $v_{\mathrm{goal}}\to u_t$ into the controller (6), the parameter update becomes

$$
\theta_t = \theta_{t-1} + \alpha(\frac{-B_t}{d^2} + \frac{-A_t-B_t\eta}{d}) + \frac{B_t}{d^2} + \frac{A_t}{d} + \eta u_t
$$

As in Adam and SGD with momentum, the memory of the optimizer states should be controlled independently of the step size. 
Therefore, we update the velocity and acceleration states with a fixed time step $\beta$, and set $\hat{\alpha} = e^{-d\beta}$:

$$
v_t=u_t+\hat{\alpha}(A_t+\beta B_t),
\qquad
a_t=\hat{\alpha}(a_{t-1}-d\beta B_t).
$$

Thus, $\eta$ controls the parameter-update interval, while $\beta$ controls the state-update interval.


## Algorithm

### Adam

```math
\begin{aligned}
        &\textbf{Input:} \ \eta,\ \beta_1,\ \beta_2,\ \epsilon \\
        &\textbf{Initialize:}\ \theta_0,\ m_0 \leftarrow 0,\ s_0 \leftarrow 0 \\
        &\textbf{for } t=1 \text{ to } T \text{ do} \\
        &\quad g_t \leftarrow \nabla f(\theta_{t-1}) \\
        &\quad m_t \leftarrow \beta_1\, m_{t-1}+(1-\beta_1)\,g_t \\
        &\quad s_t \leftarrow \beta_2\, s_{t-1}+(1-\beta_2)\,g_t^2 \\
        &\quad \hat{m}_t \leftarrow \frac{m_t}{1-\beta_1^{t}},\qquad
                \hat{s}_t \leftarrow \frac{s_t}{1-\beta_2^{t}} \\
        &\quad \theta_t \leftarrow \theta_t-\eta\,\frac{\hat{m}_t}{\sqrt{\hat{s}_t}+\epsilon} \\
        &\textbf{end for}
\end{aligned}
```

### SpringOptimizer (Ours)

```math
\begin{aligned}
        &\textbf{Input:} \ \eta,\ d,\ \beta\  \\
        &\textbf{Initialize:}\ \theta_0,\ v_0\leftarrow 0,\ a_0\leftarrow 0,
        \ \hat{\alpha}\leftarrow e^{-d\beta}\\
        &\textbf{for } t=1 \text{ to } T \text{ do} \\
        &\quad \color{red}{u_t \leftarrow -\nabla f(\theta_{t-1})} \\
        &\quad A_t \leftarrow v_{t-1}-u_t,\qquad B_t \leftarrow a_{t-1}+A_td,\qquad \alpha \leftarrow e^{-d\eta} \\ 
        &\quad \theta_t \leftarrow \theta_{t-1}
          + \alpha\left(\frac{-B_t}{d^2}+\frac{-A_t-B_t\,\eta}{d}\right)
          +\frac{B_t}{d^2}
          +\frac{A_t}{d}
          +\eta u_t \\
        &\quad v_t \leftarrow u_t+\hat{\alpha}\left(A_t+\beta B_t\right) \\
        &\quad a_t \leftarrow \hat{\alpha}\left(a_{t-1}-d\beta B_t\right) \\
        &\textbf{end for}
\end{aligned}
```


## Usage

```python
# optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.90, 0.99), weight_decay=0.05)

from springOptimizer import SpringOptimizer

optimizer = SpringOptimizer(model.parameters(), lr=4.0, d=2.11, beta=0.05, weight_decay=8e-6)
```

## Preliminary Experiments

### Image Classification

**ImageNet-1K**

|  Backbone   |     Method      | acc@1 |
|:-----------:|:---------------:|:-----:|
|   Swin-T    |      AdamW      | 81.1  |
|   Swin-T    | SpringOptimizer | 81.2  |
|  ResNet-50  |      AdamW      | 77.0  |
|  ResNet-50  | SpringOptimizer | 77.9  |

**Setup**

BASE_LR = 4.0, MIN_LR = 4e-2, WARMUP_LR = 4e-3

### Object Detection

**COCO Object Detection (2017 val)**

|   Backbone    |     Method      | mAP_0.5 | mAP_0.5:0.95 |
|:-------------:|:---------------:|:-------:|:------------:|
|  yolov3-spp   |       SGD       |  65.3   |     45.3     |
|  yolov3-spp   | SpringOptimizer |  65.2   |     45.3     |

**Setup**

BASE_LR = 0.1, MIN_LR = 1e-4

## Acknowledgements

This repository is built upon the **Controllers** section of [Spring-It-On](https://theorangeduck.com/page/spring-roll-call#controllers). 
This work was inspired by the valuable insights shared by [Jianlin Su](https://spaces.ac.cn/archives/5655) and [Daniel Holden](https://theorangeduck.com/page/spring-roll-call) through their blogs.
