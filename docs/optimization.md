# Swappable optimizers

A first-order expansion explains gradient descent:

$$L(\theta+\Delta)\approx L(\theta)+\nabla L(\theta)^T\Delta.$$

Choosing \(\Delta=-\eta\nabla L(\theta)\) subtracts
\(\eta\|\nabla L(\theta)\|^2\) in this local approximation. Large steps can overshoot.

$$\theta_{t+1}=\theta_t-\eta g_t.$$

Momentum accumulates gradients without a `(1-beta)` factor:

$$v_{t+1}=\beta v_t+g_t,\quad v_0=0,\quad
\theta_{t+1}=\theta_t-\eta v_{t+1}.$$

`beta=0` is exactly plain gradient descent. There are only these two optimizers in V1.
Both implement `step(params, grads)` and `reset()`. Dictionaries must have identical keys
and array shapes; broadcasting gradients is rejected. Each step returns new float64 arrays,
including 0D arrays for biases. Momentum state is separate for each parameter name.

Models copy and reset the supplied optimizer at each fit. No history leaks into a new model.
Each optimizer step takes O(p) time; gradient descent produces O(p) new parameter storage,
while Momentum also keeps O(p) velocity state. Batch versus stochastic training is determined
by the model's gradient computation, not by the update rule.

Tests check hand updates, quadratic convergence, shape failures, reset behavior, no mutation,
and failures that must not advance Momentum state. Loss needn't decrease every Momentum step.
