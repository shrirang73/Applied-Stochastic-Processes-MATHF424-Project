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

**American options under GARCH (Duan, 1995).** With Gaussian GARCH, the daily log return under the real-world measure is $R_t=\mu+\sqrt{h_t}\,z_t$. Write $\mu=r\Delta-\tfrac12h_t+\lambda_t\sqrt{h_t}$, which defines the unit risk premium $\lambda_t$. Duan's locally risk-neutral valuation relationship keeps the conditional variance and shifts the mean, so under the pricing measure $\xi_t=z_t+\lambda_t\sim N(0,1)$ and
$$R_t=r\Delta-\tfrac12h_t+\sqrt{h_t}\,\xi_t,\qquad h_{t+1}=\omega+\alpha\,h_t(\xi_t-\lambda_t)^2+\beta h_t.$$
Because $E[e^{\sqrt{h}\,\xi-h/2}]=1$, the discounted price $e^{-rt}S_t$ is a martingale. There is no lattice for this process, but Longstaff-Schwartz only needs simulated paths. With $\alpha=\beta=0$ the model is GBM, which the tests use as a check against the lattice.

## 8. Forecast evaluation

- **Log score.** $\frac1n\sum\log p_{t\mid t-1}(r_t)$ is a strictly proper scoring rule. Two models are compared with the Diebold-Mariano statistic, using a Newey-West variance of the score differences.
- **VaR.** Kupiec's likelihood-ratio test checks the violation *rate*. Christoffersen's test checks that violations are *independent* (no clustering). Their sum is $\chi^2_2$ (conditional coverage).
- **Probability forecasts.** The Brier score and log loss are proper. Reliability diagrams show calibration. Confidence intervals come from a moving-block bootstrap, because 63-day windows that start 5 days apart overlap.

## 9. Multiple testing in backtests

**Deflated Sharpe ratio** (Bailey & López de Prado, 2014). The probabilistic Sharpe ratio of a strategy with per-period Sharpe $\widehat{SR}$ over $n$ periods, skewness $\gamma_3$ and kurtosis $\gamma_4$ is
$$\mathrm{PSR}(SR^*)=\Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{n-1}}{\sqrt{1-\gamma_3\widehat{SR}+\tfrac{\gamma_4-1}{4}\widehat{SR}^2}}\right).$$
If $N$ unskilled strategies are tried and their Sharpe estimates have variance $V$, the best of them is expected to reach
$$SR_0=\sqrt V\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac1N\right)+\gamma\,\Phi^{-1}\!\left(1-\tfrac1{Ne}\right)\right],\qquad \gamma\approx0.5772.$$
The deflated Sharpe ratio is $\mathrm{PSR}(SR_0)$: the probability that the chosen strategy beats the best that luck alone would produce.

**Hansen's SPA test** (2005). With $d_{k,t}$ the excess return of setting $k$ on day $t$, test $H_0:\max_k E[d_k]\le0$ with $T=\max_k\sqrt n\,\bar d_k/\hat\omega_k$. The null distribution comes from the stationary bootstrap (blocks with geometric lengths). Each bootstrap mean is re-centred: settings with clearly negative means keep them, so poor settings cannot inflate the null distribution. White's reality check, which re-centres every setting, gives the conservative upper bound.

**Hold-out.** A setting chosen on 2017-2022 is judged only on 2023 onwards. The rank correlation between the two periods' Sharpe ratios shows whether in-sample winners stay winners.

## 10. Implementation checks

**Futures execution.** Indian cash equities cannot be held short overnight, so a pairs book trades single-stock futures. Each leg becomes a whole number of lots, with lot sizes set at the start of each trading window so that one lot is worth about Rs 7.5 lakh. A trade needing less than half a lot on either leg cannot be placed, and the achievable hedge ratio is the nearest whole-lot ratio. Open positions roll on the last trading day of each month at an assumed 4 bp per leg, and margin is 20% of notional. Futures are assumed to move with the adjusted spot price, so basis risk is ignored. These are stated assumptions, not historical contract data.

**Point-in-time universe.** Choosing today's large caps and testing them over the past only includes companies that did well (survivorship bias). The check rebuilds the universe at every formation date. The candidates are today's 20 stocks plus large, liquid names from the same sectors that later fell sharply or were merged away. In each sector it keeps the five with the highest average traded value (close × volume) over that formation window only. Free data still lacks some delisted names, so this reduces the bias rather than removing it.
