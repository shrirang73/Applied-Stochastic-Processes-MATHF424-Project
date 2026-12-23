# Theory notes

Short derivations behind each module, with the course concepts they use.

## 1. Geometric Brownian motion and its estimator

$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$. By Itô's lemma $d\log S_t = (\mu - \tfrac12\sigma^2)dt + \sigma dW_t$, so daily log returns
$r_t \overset{iid}{\sim} N\big((\mu-\tfrac12\sigma^2)\Delta, \sigma^2\Delta\big)$ and the MLE is the sample mean and variance.

The drift is the weak point: $\operatorname{se}(\hat\mu) \approx \sigma/\sqrt{T_{\text{years}}}$. With $\sigma = 35\%$ (HAL) and two years of data,
$\operatorname{se}(\hat\mu)\approx 25\%$ per year. That is why section 4 of the results compares trailing, zero and expanding-window drifts.

## 2. Merton jump-diffusion

$d\log S_t = \alpha\,dt + \sigma dW_t + dJ_t$, with $J_t=\sum_{i\le N_t} Y_i$, $N_t\sim\text{Poisson}(\lambda t)$ and $Y_i\sim N(\mu_J,\sigma_J^2)$.
Conditioning on the number of jumps in a day gives a Poisson mixture of normals:

$$p(r) = \sum_{n\ge0} e^{-\lambda\Delta}\frac{(\lambda\Delta)^n}{n!}\,\phi\!\left(r;\ \alpha\Delta + n\mu_J,\ \sigma^2\Delta + n\sigma_J^2\right).$$

## 3. GARCH(1,1)-t

$r_t = \mu + \sqrt{h_t}\,z_t$ and $h_t = \omega + \alpha (r_{t-1}-\mu)^2 + \beta h_{t-1}$, with $z_t$ unit-variance Student-t.
The persistence is $\alpha+\beta$, and a shock to variance decays with half-life $\log(1/2)/\log(\alpha+\beta)$.
The $k$-step variance forecast is $\bar h + (\alpha+\beta)^{k-1}(h_{t+1}-\bar h)$, where $\bar h=\omega/(1-\alpha-\beta)$.

## 4. Markov regime switching (hidden Markov model)

A hidden two-state Markov chain $S_t$ with transition matrix $P$ chooses the return distribution:
$r_t\mid S_t=k \sim N(m_k, s_k^2)$.

- **Forward filter** (real time): $\alpha_t \propto (\alpha_{t-1}P)\odot b_t$, where $b_t(k)=\phi(r_t; m_k, s_k)$.
- **Backward pass and smoothing:** $\beta_t = P(b_{t+1}\odot\beta_{t+1})/c_{t+1}$ and $\gamma_t\propto\alpha_t\odot\beta_t$.
- **EM (Baum-Welch) M-step:** $\hat P_{ij}\propto\sum_t \xi_t(i,j)$; the means and variances are $\gamma$-weighted moments.

The time spent in state $k$ is geometric, so the expected spell is $1/(1-P_{kk})$ days. The long-run share of time in each state is the stationary distribution $\pi = \pi P$.

## 5. Ornstein-Uhlenbeck spread

$dX_t = \theta(\mu - X_t)dt + \sigma dW_t$. The exact discretisation is an AR(1):

$$X_{t+\Delta} = \mu + (X_t-\mu)e^{-\theta\Delta} + \varepsilon,\qquad \varepsilon\sim N\!\Big(0, \tfrac{\sigma^2}{2\theta}(1-e^{-2\theta\Delta})\Big).$$

So the MLE is OLS, the half-life is $\log 2/\theta$, and the stationary distribution is $N(\mu, \sigma^2/2\theta)$.

## 6. First-passage probabilities

For $X_t = \nu t + \sigma W_t$ (with $\nu=\mu-\tfrac12\sigma^2$) and a barrier $b>0$, the reflection principle combined with a Girsanov change of measure gives

$$\mathbb P(\tau_b\le T) = \Phi\!\left(\frac{-b+\nu T}{\sigma\sqrt T}\right) + e^{2\nu b/\sigma^2}\,\Phi\!\left(\frac{-b-\nu T}{\sigma\sqrt T}\right).$$

With $\nu=0$ and $\sigma=1$ this reduces to the classic reflection formula $2\,\mathbb P(Z>b/\sqrt T)$, which ignores both the drift and the volatility of real prices.
Prices are observed only at daily closes, so we apply the Broadie-Glasserman-Kou correction: shift the barrier by $e^{\pm 0.5826\,\sigma\sqrt{\Delta}}$.

The Monte Carlo check uses the Brownian bridge. Between grid points $x_i, x_{i+1} < b$, the path crosses $b$ with probability $\exp\{-2(b-x_i)(b-x_{i+1})/\sigma^2\Delta\}$. This makes the simulation unbiased for continuous monitoring.

## 7. Optimal stopping

**Optional vs optimal stopping.** The *optional* stopping theorem says that for a martingale and a bounded stopping time, $E[X_\tau]=E[X_0]$: no stopping rule changes the expected value. *Optimal* stopping instead chooses a stopping time to maximise $E[e^{-r\tau}g(X_\tau)]$. That problem is only interesting when $X$ is not a martingale, for example when it mean-reverts.

**Bellman equation on a Markov chain.** Approximate the OU process by a finite Markov chain: grid points $x_i$, with
$P_{ij} = \mathbb P(X_{t+\Delta}\in \text{cell}_j \mid X_t = x_i)$ computed exactly from the Gaussian transition. The value function then satisfies

$$V = \max\big(g,\ e^{-r\Delta}PV\big).$$

We solve this by **policy iteration**:
1. Fix a stopping set $S$.
2. Solve the linear system $(I-\beta P_{CC})V_C = \beta P_{CS}g_S$ on the continuation set $C$.
3. Update $S=\{g\ge\beta PV\}$.
4. Repeat until $S$ stops changing. This takes a handful of iterations.

**Pairs trading (Leung & Li, 2015).**
- Exit: $V(x)=\sup_\tau E_x[e^{-r\tau}(X_\tau-c)]$.
- Entry: $J(x)=\sup_\nu E_x[e^{-r\nu}(V(X_\nu)-X_\nu-c)]$.

In continuous time the exit threshold solves $F(b)=(b-c)F'(b)$, where
$F(x)=\int_0^\infty u^{r/\theta-1}e^{\sqrt{2\theta/\sigma^2}(x-\mu)u-u^2/2}du$, the increasing solution of the OU generator equation $\mathcal LF=rF$. The tests confirm that the Markov-chain thresholds converge to these values as $\Delta\to0$.

**American options and Longstaff-Schwartz.** Going backwards in time, regress the realised discounted cash flows of in-the-money paths on Laguerre polynomials of $S_t$. This estimates the continuation value $E[\,\cdot\mid S_t]$; exercise where the payoff exceeds it. Applying the fitted rule to an *independent* set of paths gives a low-biased price, which we check against a 2,000-step CRR lattice.

## 8. Forecast evaluation

- **Log score.** $\frac1n\sum\log p_{t\mid t-1}(r_t)$ is a strictly proper scoring rule. Two models are compared with the Diebold-Mariano statistic, using a Newey-West variance of the score differences.
- **VaR.** Kupiec's likelihood-ratio test checks the violation *rate*. Christoffersen's test checks that violations are *independent* (no clustering). Their sum is $\chi^2_2$ (conditional coverage).
- **Probability forecasts.** The Brier score and log loss are proper. Reliability diagrams show calibration. Confidence intervals come from a moving-block bootstrap, because 63-day windows that start 5 days apart overlap.
