---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 2. Chance, Probability and Stochastic Processes

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 2.
```

```{admonition} Core ideas
:class: tip
1. Probability starts from betting: chances and odds of favorable outcomes, made exact by urn models and formalized by Kolmogorov's axioms. Probabilities belong to the random variable; relative frequencies belong to the experiment.
2. Joint, marginal and conditional probabilities, and Bayes' rule, let us update beliefs about hidden parameters or competing models as data arrive.
3. Sums of independent random numbers settle down: the sample mean converges, and with finite variance the sum becomes Gaussian. Without finite variance the limits are other α-stable laws with power-law tails.
4. Complex systems are full of fat-tailed data. Pareto, Zipf, Zipf–Mandelbrot, q-exponential and Student-t laws have power-law tails; exponential, stretched exponential, Gumbel, Weibull, Gamma and Gompertz laws do not, and a Lambert-W family contains several of them as special cases.
5. Processes are classified by memory: Bernoulli (none), Markov (the present state only) and path-dependent (the whole history). Binomial, multinomial and Poisson statistics describe memoryless processes.
6. Path-dependent processes such as the Pólya urn can break ergodicity and the convergence of averages. Driven dissipative systems, whose sample space grows when driven and shrinks while relaxing, naturally produce power laws.
```

```{code-cell} python
:tags: [remove-cell]
# Plot style shared by all figures in this chapter.
import numpy as np
import matplotlib.pyplot as plt
from myst_nb import glue
%config InlineBackend.figure_format = "retina"

c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"   # categorical colors
ink, ink2, bg = "#0b0b0b", "#52514e", "#fcfcfb" # text, secondary text, background
plt.rcParams.update({
    "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
    "text.color": ink, "axes.labelcolor": ink2, "axes.edgecolor": ink2,
    "xtick.color": ink2, "ytick.color": ink2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.constrained_layout.use": True,
})
```

## 2.1 Why a probabilistic description is unavoidable

Even a deterministic world would have to be described probabilistically, because non-linear dynamics amplifies any finite measurement error (Chapter 1) and no instrument records initial states with infinite precision. Some systems contain genuine sources of chance; in others randomness appears because we describe them coarsely. Either way it must be quantified. This chapter is a compact tour of what later chapters need: trials and urns, random variables and moments, conditional probability and Bayesian updating, limit theorems, the distributions met in complex systems, and processes classified by memory. Stochastic, random and probabilistic are used as synonyms.

Probability theory handles "known unknowns": the next outcome is unknown, but the list of possible outcomes, the **sample space**, is known. Evolution and innovation also create "unknown unknowns", outcomes that could not be listed in advance (Chapter 5); here the sample space is fixed or changes in a known way.

### Trials, bets, chances and odds

A **trial** picks one event from a set of possible events, its sample space. A **bet** splits the sample space into favorable and unfavorable events. If $W$ equally likely events contain $n_f$ favorable and $n_u = W - n_f$ unfavorable ones, the **chances** for winning are $q = n_f : W$ and the **odds** for winning are $o = n_f : n_u$. Chances for and against add to one, odds for and against multiply to one, and

\begin{equation*}
q = \frac{o}{1+o}, \qquad o = \frac{q}{1-q}
\tag{2.1}
\end{equation*}

Betting on a six with a fair die gives chances 1:6 and odds 1:5. Empirical chances should be kept apart from the abstract probability measure built on them, much as a measured distance differs from a metric.

An **experiment** decides which properties (**observables**) of a process are recorded and how. Each observable becomes a **random variable** $X$, whose value is not known before it is measured and cannot be deduced from earlier outcomes; a trial assigns it an observed value $x$. Two experiments on one process may record different variables, say the face of a die and where it comes to rest. Variables whose outcome is certain in advance are **deterministic**. "System" stresses the observables seen together, "process" their sequence in time; for independent variables, throwing $N$ dice at once or one die $N$ times is the same, but with interdependent variables the two views must be kept apart. Formally, a random process assigns a random variable $X(n)$, possibly vector-valued, to each time point $n$; Bernoulli, Poisson and Wiener processes are classic examples.

### Urns as programmable random generators

An **urn** holds balls that differ in one property (color, number) and are drawn blindly. Urns realize any rational chance: 7 white and 54 black balls give chances 7:61 for white, and only ratios matter. If $a_i$ balls of color $i$ are present, the probability of drawing $i$ is $q_i = a_i/|a|$. What happens after a draw defines the process. Returning the ball keeps the probabilities fixed (multinomial statistics, Section 2.5). Keeping it changes the urn, a first case of history dependence: the number $k$ of marked balls in $n$ draws from an urn with $K$ marked balls among $M$ is then **hypergeometric**,

\begin{equation*}
q_i = \frac{a_i}{|a|}, \quad |a| = \sum_{i=1}^{W} a_i, \qquad P(k \mid n, K, M) = \binom{K}{k}\binom{M-K}{n-k}\Big/\binom{M}{n}
\tag{2.2}
\end{equation*}

where $a = (a_1,\dots,a_W)$ are the multiplicities and $q$ is the **probability distribution**, with $\sum_i q_i = 1$. Returning the ball with extra balls of the same color gives the self-reinforcing **Pólya urn** (Section 2.5). Rules can be arbitrarily elaborate, and networks of urns whose draws alter each other's contents can model a wide range of path-dependent processes.

Probability and information are entwined in four ways. **Prior information** is what we know before a trial, and because probabilities depend on it, observers with different knowledge legitimately assign different probabilities to one event. **Posterior information** is what experiments add, used to infer parameters (Section 2.2). **Information-theoretic information** is the minimal code length for sending a message through a channel (Chapter 6). **Algorithmic information**, named after Kolmogorov, Chaitin and Solomonoff, measures the length of the shortest program that reproduces a process; it is related to, but distinct from, information rates. The payoff of all this is that randomness in single trials often becomes regularity in aggregates: statistical physics derives the ideal gas law from molecular statistics, so a thermometer reads a statistical property. Comparable "thermometers" for ecosystems, societies or river basins far from equilibrium are still missing.

## 2.2 Probability as a measure

### Axioms, distributions and frequencies

Kolmogorov built probability on set and measure theory. A function $P$ on subsets $A$ of the sample space $\Omega$ is a **probability measure** if

\begin{equation*}
\begin{aligned}
&\text{(positivity)} && P(A) \ge 0 \ \text{ for all } A \subseteq \Omega,\\
&\text{(normalization)} && P(\Omega) = 1,\\
&\text{(}\sigma\text{-additivity)} && P\Big(\bigcup_{k} A_k\Big) = \sum_{k} P(A_k) \ \text{ for pairwise disjoint } A_1, A_2, \ldots
\end{aligned}
\tag{2.3}
\end{equation*}

For a finite sample space the third axiom says $P(A) = \sum_{i\in A} P(i)$; the chance of color $i$ or $j$ is $q_i + q_j$. A sample $x = (x_1,\dots,x_N)$ from $N$ repeated trials has a **histogram** $k = (k_1,\dots,k_W)$ counting each event, and **relative frequencies** (the empirical distribution). Together with the **cumulative distribution function** (cdf) and the **probability density function** (pdf),

\begin{equation*}
Q(x) = P(X \le x), \qquad \rho(x) = \frac{dQ}{dx}, \qquad P(y < X \le x) = \int_y^x \rho(x')\,dx', \qquad p_i = \frac{k_i}{N}
\tag{2.4}
\end{equation*}

For discrete variables the weights are $q_i = Q(i) - Q(i-1)$; for continuous ones only intervals carry probability. Both $q$ and $p$ obey the axioms, yet $q$ belongs to the random variable and stays fixed, whereas $p$ belongs to the particular experiment and varies between repetitions. The histogram is itself random, and its distribution can be computed for simple processes (Section 2.5).

### Moments and cumulants

The **expectation** of a function $f(X)$, the sample average, and the **variance** are

\begin{equation*}
\langle f(X)\rangle = \sum_{i\in\Omega} P(X=i)\,f(i), \qquad \overline{f(x)} = \frac{1}{N}\sum_{n=1}^{N} f(x_n), \qquad \sigma^2(X) = \langle (X - \mu)^2\rangle = \langle X^2\rangle - \mu^2
\tag{2.5}
\end{equation*}

with an integral over the density for continuous $X$. Taking $f(x) = x^m$ gives the $m$-th **moment**; $\mu = \langle X\rangle$ is the mean. The sample variance is sometimes multiplied by $N/(N-1)$ to remove its bias. **Cumulants** $\kappa_n$ are the coefficients of the cumulant-generating function,

\begin{equation*}
K(t) = \ln\langle e^{tX}\rangle = \sum_{n=1}^{\infty}\kappa_n\,\frac{t^n}{n!}, \qquad \kappa_1 = \mu, \quad \kappa_2 = \sigma^2
\tag{2.6}
\end{equation*}

All cumulants beyond the second vanish for a Gaussian, so higher ones measure non-Gaussian shape. Cumulant-type quantities of increments, through the Kramers–Moyal expansion and Pawula's theorem, also help to tell Markov processes from processes with longer memory.

### Several random variables and Bayes' rule

Two random variables are **equal in distribution**, $X \overset{d}{=} Y$, if they share a distribution function, and of the **same type** if they differ only by a shift and a rescaling (which requires numerical outcomes). Observing $X_1$ and $X_2$ together defines a joint variable on $\Omega_1\times\Omega_2$ with **joint probability** $P(X_1\in A_1, X_2\in A_2)$. Letting one variable range over everything gives the **marginal** of the other, and they are **statistically independent** when the joint probability factorizes:

\begin{equation*}
\begin{aligned}
&X \overset{d}{=} aY + b \ \ (a>0), \qquad P(X_1\in A_1) = P(X_1\in A_1, X_2\in\Omega_2),\\
&P(X_1\in A_1, X_2\in A_2) = P(X_1\in A_1)\,P(X_2\in A_2) \quad \text{(independence)}
\end{aligned}
\tag{2.7}
\end{equation*}

The product rule is easy to see with two black and three gray balls drawn twice with replacement: 4 of 25 equally likely ordered pairs are black–black, so $P = (2/5)^2$. Independent, identically distributed variables are called **i.i.d.**; drawing without replacement or from a Pólya urn makes draws dependent. The **conditional probability** and, writing the joint probability as a product in both orders and marginalizing over hypotheses $H_b$, **Bayes' rule** are

\begin{equation*}
P(A_1 \mid A_2) = \frac{P(A_1, A_2)}{P(A_2)}, \qquad P(H_b \mid x, I) = \frac{P(x \mid H_b, I)\,P(H_b \mid I)}{\sum_{b'} P(x \mid H_{b'}, I)\,P(H_{b'} \mid I)}
\tag{2.8}
\end{equation*}

where $x$ are the data, $I$ the background information, $P(H_b\mid I)$ the **prior**, $P(x\mid H_b, I)$ the **likelihood** from a model of how the data were generated, and $P(H_b\mid x, I)$ the **posterior**. Under independence, conditioning changes nothing. Bayes' rule turns a forward model (parameters to data) into an inverse statement (data to parameters or models). With no other knowledge a uniform prior is the natural start, and each posterior becomes the prior for the next data set, so beliefs sharpen as evidence accumulates; if no hypothesis ever becomes convincing, the assumed model set $I$ was probably wrong. Section 2.6 works an example.

The labels "objective" and "subjective" probability mislead. A frequentist treats probabilities as real and data as samples, estimates probabilities from repeatable experiments, and rejects a null hypothesis $H_0$ (for example, that two samples share a distribution) at significance level $\alpha$ when a test statistic with known null distribution yields a p-value below $\alpha$. A Bayesian treats the data as given and models and parameters as uncertain, speaks of the probability of predicting correctly, and can assign probabilities to events never observed or not repeatable. The mathematics is the same for both.

## 2.3 Adding random numbers: limit theorems

### Convergence of sample means

Limits of random variables can be defined through their distribution functions, for example by pointwise convergence $q_i(n) \to \bar q_i$ for every $i$; for practical work the precise notion matters little. Cardano already noticed that averages improve with more measurements. For i.i.d. $X(n)$ with mean $\mu$ and sample mean $y_N = (x_1+\dots+x_N)/N$, the **weak** and **strong laws of large numbers** state

\begin{equation*}
\lim_{N\to\infty} P\big(|y_N - \mu| > \epsilon\big) = 0 \ \ \text{for every } \epsilon > 0, \qquad P\Big(\lim_{N\to\infty} y_N = \mu\Big) = 1
\tag{2.9}
\end{equation*}

(convergence in probability and almost surely). Neither says how large $N$ must be; rates of convergence are the subject of the Berry–Esseen theorem. A finite mean is required, a finite variance is not.

### Convolution and the central limit theorem

If $X$ and $Y$ are independent with densities $f$ and $g$, the density of $Z = X + Y$ is their **convolution**,

\begin{equation*}
\rho_Z(z) = \iint f(x)\,g(y)\,\delta(z - x - y)\,dx\,dy = \int_{-\infty}^{\infty} f(x)\,g(z - x)\,dx \equiv (f * g)(z)
\tag{2.10}
\end{equation*}

where $\delta$ is the Dirac delta. Convolution is commutative, associative and linear; two uniform densities (two dice) give a triangle. A sum of $N$ i.i.d. variables has the $N$-fold convolution as its density, and the **central limit theorem** (Lévy–Lindeberg form) says where it goes when $\mu$ and $\sigma^2$ are finite:

\begin{equation*}
\begin{aligned}
&Y(N) = \frac{1}{\sqrt N}\sum_{n=1}^{N}\big(X(n) - \mu\big) \ \xrightarrow{d}\ \mathcal N(0, \sigma^2),\\
&p_{\text{normal}}(x \mid \mu, \sigma) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left[-\frac{(x-\mu)^2}{2\sigma^2}\right], \qquad \langle (X-\mu)^{2m}\rangle = \sigma^{2m}(2m-1)!!
\end{aligned}
\tag{2.11}
\end{equation*}

whatever the shape of the original density; odd central moments of the normal density vanish. A sum of two independent Gaussians is Gaussian with variance $\sigma_1^2+\sigma_2^2$, so the Gaussian is a fixed point of convolution, and the theorem adds that it attracts.

For a product $Y(N) = \prod_i X(i)$ of positive i.i.d. factors, $\ln Y$ is a sum, so the theorem applies to logarithms. $U = e^{V}$ with $V \sim \mathcal N(\mu, \sigma^2)$ is **log-normal**:

\begin{equation*}
p_{\text{log-normal}}(x \mid \mu,\sigma) = \frac{1}{x\sqrt{2\pi}\,\sigma}\exp\!\left[-\frac{(\ln x - \mu)^2}{2\sigma^2}\right], \quad \langle U\rangle = e^{\mu + \sigma^2/2}, \quad \sigma^2(U) = e^{2\mu+\sigma^2}\big(e^{\sigma^2}-1\big)
\tag{2.12}
\end{equation*}

where $\mu$ and $\sigma$ refer to $\ln U$, not to $U$. Log-normals play for multiplicative processes (and geometric means) the role Gaussians play for additive ones. Over a few decades they can mimic power laws, which makes them easy to confuse in data; hydraulic conductivity is a familiar hydrological example.

### Stable laws and the generalized limit theorem

A random variable is **stable** if a combination of two independent copies has the same type as a third; sums then rescale with a characteristic exponent $0 < \alpha \le 2$. For the symmetric case the characteristic function is simple even where the density is not:

\begin{equation*}
\begin{aligned}
&a X(1) + b X(2) \overset{d}{=} c X(3) + d, \qquad \sum_{n=1}^{N} X(n) \overset{d}{=} c_N X + d_N, \quad c_N \propto N^{1/\alpha},\\
&\langle e^{ikX}\rangle = \exp\!\big(i\delta k - \gamma^{\alpha}|k|^{\alpha}\big), \qquad p(x) \propto |x|^{-(1+\alpha)} \ \ \text{for large } |x|, \ \alpha < 2
\end{aligned}
\tag{2.13}
\end{equation*}

The Gaussian is the case $\alpha = 2$, with $c^2 = a^2 + b^2$. The four parameters are the **characteristic exponent** $\alpha$, the **skewness** $\beta$ (zero above), the **scale** $\gamma$ (meaningful even without a variance) and the **location** $\delta$. A variable belongs to the **domain of attraction** of $Y$ if suitably rescaled and shifted sums converge in distribution to $Y$, and the possible limits are exactly the α-stable laws. This is the generalized central limit theorem: i.i.d. summands with tails $\propto |x|^{-(1+\alpha)}$, $\alpha < 2$, converge to an α-stable law, not to a Gaussian. Besides the Gaussian only two stable densities have closed forms, the **Cauchy** ($\alpha = 1$) and the one-sided **Lévy** ($\alpha = 1/2$) distributions,

\begin{equation*}
p_{\text{Cauchy}}(x \mid \gamma, \mu) = \frac{1}{\pi}\,\frac{\gamma}{(x-\mu)^2 + \gamma^2}, \qquad p_{\text{Lévy}}(x \mid \gamma, \mu) = \sqrt{\frac{\gamma}{2\pi}}\,\frac{e^{-\gamma/[2(x-\mu)]}}{(x-\mu)^{3/2}}, \ x > \mu
\tag{2.14}
\end{equation*}

The Cauchy density decays as $x^{-2}$, has no mean or variance, and appears in resonances. The Lévy density decays as $x^{-3/2}$, has no mean, and gives first-passage times of Brownian motion to a target. Densities decaying much more slowly than an exponential, usually as power laws, are called **fat-tailed** (synonyms: heavy- or long-tailed); extreme values then carry a large share of the probability.

```{code-cell} python
:tags: [hide-input]
# Law of large numbers and CLT: finite-variance versus fat-tailed summands.
from scipy.stats import norm
rng = np.random.default_rng(42)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.9))
n = np.arange(1, 10001)
for k in range(3):
    ax1.semilogx(n, np.cumsum(rng.exponential(1.0, n.size)) / n, color=c1, lw=1, label="Exponential" if k == 0 else None)
    ax1.semilogx(n, np.cumsum(rng.standard_cauchy(n.size)) / n, color=c2, lw=1, label="Cauchy" if k == 0 else None)
ax1.set_ylim(-4, 5); ax1.set_title("(a)"); ax1.legend(fontsize=9)
ax1.set_xlabel("Sample size $N$"); ax1.set_ylabel("Running sample mean")
M, m, alpha = 20000, 50, 1.5
s_exp = (rng.exponential(1.0, (M, m)).sum(1) - m) / np.sqrt(m)
s_par = ((rng.pareto(alpha, (M, m)) + 1).sum(1) - m * alpha / (alpha - 1)) / m ** (1 / alpha)
xs = np.logspace(-1, 2, 60)
for s, col, lab in ((s_exp, c1, "Exponential sums"), (s_par, c2, r"Pareto sums, $\alpha=1.5$")):
    ax2.loglog(xs, [(s > v).mean() for v in xs], color=col, label=lab)
ax2.loglog(xs, norm.sf(xs), color=ink2, ls="--", label="Gaussian")
ax2.set_ylim(1e-4, 1); ax2.set_title("(b)"); ax2.legend(fontsize=8)
ax2.set_xlabel("Standardized sum $y$"); ax2.set_ylabel("$P(Y > y)$")
glue("clt_par_tail", float((s_par > 10).mean() * 100), display=False)
plt.show()
```

*Figure 2.1. (a) Running means of exponential variables (mean 1) settle down; those of Cauchy variables keep jumping because single huge values dominate. (b) Upper tails of standardized sums of 50 variables. Exponential sums are already close to Gaussian; sums of Pareto variables with infinite variance, rescaled by $N^{1/\alpha}$, keep a power-law tail, with {glue:text}`clt_par_tail:.1f`% of them above 10, where the Gaussian predicts essentially none.*

A **Lévy flight** is a random walk $X_{t+1} = X_t + \Delta X_t$ with i.i.d. fat-tailed increments (any fat-tailed law will do, the Lévy law being just one option); smaller tail exponents make paths jumpier, with long excursions between bouts of local wandering. Their continuous-time versions, Lévy processes, obey a fractional Fokker–Planck equation,

\begin{equation*}
\frac{\partial p(x,t)}{\partial t} = -\frac{\partial}{\partial x}\big[v(x,t)\,p(x,t)\big] + \frac{\partial^{\alpha}}{\partial |x|^{\alpha}}\big[D(x,t)\,p(x,t)\big]
\tag{2.15}
\end{equation*}

where $v$ is a drift velocity, $D$ a generalized diffusion coefficient and $\partial^\alpha/\partial|x|^\alpha$ a fractional derivative, defined as multiplication by $-|k|^{\alpha}$ in Fourier space. Anomalous solute spreading in heterogeneous aquifers is one hydrological use.

## 2.4 A catalog of distributions

Beyond the stable family no general limit theorem explains the many fat-tailed laws of complex systems; about five mechanisms do (criticality and self-organized criticality, multiplicative processes with constraints, preferential growth and sample-space reduction; Chapter 3). Each law is given as a density $p(x)$, the form used in fitting; several names often denote one law.

### Power-law tails

The **Pareto** distribution is a pure power law above $x_0$; the discrete **Zipf** and **Zipf–Mandelbrot** laws over $i = 1, \ldots, N$ are its relatives:

\begin{equation*}
\begin{aligned}
&p(x \mid x_0, \alpha) = \frac{\alpha x_0^{\alpha}}{x^{\alpha+1}} \ (x \ge x_0), \qquad \langle X\rangle = \frac{\alpha x_0}{\alpha - 1}\ (\alpha>1), \qquad \sigma^2 = \frac{\alpha x_0^2}{(\alpha-1)^2(\alpha-2)}\ (\alpha>2),\\
&p_{\text{Zipf}}(i) = \frac{i^{-s}}{\sum_{j=1}^{N} j^{-s}}, \qquad p_{\text{ZM}}(i) = \frac{(i + c)^{-s}}{\sum_{j=1}^{N}(j+c)^{-s}}
\end{aligned}
\tag{2.16}
\end{equation*}

The $m$-th Pareto moment exists only for $\alpha > m$; the law was introduced for wealth. In the Zipf laws $s$ is the exponent and $c > -1$ an offset; for $N\to\infty$ and $s > 1$ the normalizations become the Riemann and Hurwitz zeta functions. A rank–frequency plot with slope $-1$ is called **Zipf's law** (Auerbach for city sizes, Zipf for word counts); explanations include random typing, preferential (Yule–Simon) growth and sample-space reduction (Section 2.5). The **q-exponential** (**Tsallis**) law, which maximizes the Tsallis entropy (Chapter 6), and the **Student-t** law are

\begin{equation*}
\begin{aligned}
&e_q(x) = \big[1 + (1-q)\,x\big]_+^{1/(1-q)}, \qquad p(x \mid q, \gamma) = \frac{1}{Z}\,e_q(-\gamma x),\\
&p(x \mid \nu) = \frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\;\Gamma\!\left(\frac{\nu}{2}\right)}\left(1 + \frac{x^2}{\nu}\right)^{-(\nu+1)/2}
\end{aligned}
\tag{2.17}
\end{equation*}

where $[\,\cdot\,]_+ = \max(\cdot, 0)$, $\gamma$ is a scale, $Z$ a normalization, $\nu$ the degrees of freedom and $\Gamma$ the Gamma function. As $q\to1$ the q-exponential becomes the exponential; for $1 < q < 2$ it is normalizable with tail $\propto x^{-1/(q-1)}$; for $q < 1$ it vanishes beyond $x = 1/[(1-q)\gamma]$. Expanding the bracket shows it is a Zipf–Mandelbrot law with $s = 1/(q-1)$ and $c = 1/[(q-1)\gamma]$, and with a squared argument it gives the q-Gaussian. The Student-t is such a q-Gaussian, with tails $\propto |x|^{-(\nu+1)}$, and tends to the standard normal as $\nu\to\infty$. Gosset derived it at the Guinness brewery for $T = \sqrt N(\bar x - \mu_0)/s$, the standardized sample mean with the standard deviation $s$ estimated from a small sample: the statistic of the t-test.

### Exponential-type tails

The **exponential** (in physics **Boltzmann**) and **stretched exponential** laws are

\begin{equation*}
p(x \mid \beta) = \beta\,e^{-\beta x} \ (x \ge 0), \qquad p(E) = \frac{e^{-E/(k_B T)}}{Z}, \qquad p(x \mid b, d) = \frac{b\,d}{\Gamma(1/d)}\,e^{-(bx)^{d}} \ (x > 0)
\tag{2.18}
\end{equation*}

The exponential arises for runs of independent events (exactly $n$ repetitions have probability $q^n(1-q)$), for waiting times of a Poisson process, and for energies $E$ in thermal equilibrium at temperature $T$. It alone keeps its form when shifted: truncated at any $x_{\min}$ it is again exponential (the memoryless property). The stretched exponential, with scale $b$ and exponent $d$, gives a straight line of slope $d$ when $\ln[-\ln(p/p(0))]$ is plotted against $\ln x$; it describes relaxation in disordered materials. The **Gumbel** law governs maxima of samples from exponential-type (including normal) parents and is the workhorse of flood and rainfall frequency analysis (see [Statistical Hydrology](https://hydroclimatol.com/statistical-hydrology/)); the **Weibull** law describes lifetimes:

\begin{equation*}
p_{\text{Gumbel}}(x) = \frac{1}{\gamma}\exp\!\big[-(z + e^{-z})\big], \qquad p_{\text{Weibull}}(x) = \frac{k}{\gamma}\,z^{k-1}e^{-z^{k}} \ (z > 0), \qquad z = \frac{x - \delta}{\gamma}
\tag{2.19}
\end{equation*}

with location $\delta$, scale $\gamma$ and Weibull shape $k$. The failure rate falls for $k < 1$ (early failures from defects), is constant for $k = 1$ (exponential) and rises for $k > 1$ (wear-out); $k = 2$ is the Rayleigh law, the Weibull tail is a stretched exponential with $d = k$, and if $X$ is standard exponential then $X^{1/k}$ is Weibull. The **Gamma** law combines a power law with an exponential cutoff, and the **Gompertz** law comes from demography and lifespans (it also gives lengths of self-avoiding walks on random networks):

\begin{equation*}
p_{\Gamma}(x) = \frac{\beta^{\alpha}}{\Gamma(\alpha)}\,x^{\alpha-1}e^{-\beta x}, \quad \langle X\rangle = \frac{\alpha}{\beta}, \quad \sigma^2 = \frac{\alpha}{\beta^2}; \qquad p_{\text{Gompertz}}(x) = b\,\eta\,\exp\!\big(\eta + bx - \eta\,e^{bx}\big)
\tag{2.20}
\end{equation*}

with Gamma shape $\alpha$ and rate $\beta$, and Gompertz scale $b > 0$ and shape $\eta > 0$ ($x \ge 0$). The Gamma family contains the exponential and chi-squared laws, follows from maximum entropy with fixed mean and mean logarithm, models rainfall amounts and drought durations, and fits power laws truncated by finite sample size.

### One family for many tails

Exponentials, power laws and stretched exponentials are special cases of a three-parameter **generalized (Lambert-W) exponential**,

\begin{equation*}
\mathcal E_{c,d,r}(x) = \exp\!\left\{-\frac{d}{1-c}\Big[W_k\!\big(B\,(1 - x/r)^{1/d}\big) - W_k(B)\Big]\right\}, \qquad B = \frac{(1-c)r}{1-(1-c)r}\,\exp\!\left[\frac{(1-c)r}{1-(1-c)r}\right]
\tag{2.21}
\end{equation*}

where $W_k$ denotes the Lambert-W function on branch $k$ ($k = 0$ for $d \ge 0$, $k = -1$ for $d < 0$), $0 < c \le 1$ is a scaling parameter, $d$ a shape parameter and $r$ a scale constrained by $c$ and $d$; distributions are $p(x) \propto \mathcal E_{c,d,r}(-\beta x)$. The limit $(c,d) = (1,1)$ is the exponential, $d = 0$ gives q-exponentials with tails $\propto x^{-1/(1-c)}$, and $c = 1$, $d > 0$ gives stretched-type exponentials. The family appears for strongly correlated, history-dependent systems (Chapter 6). As a rule of thumb, most distributions met in practice either decay exponentially or end in a power law.

## 2.5 Processes and memory

A process of length $N$ is a sequence $X(1),\dots,X(N)$, each with its own sample space, described by the probability of a whole path and by the conditional probability of the next step,

\begin{equation*}
P\big(X(1) = x_1, \ldots, X(N) = x_N\big), \qquad P\big(X(N+1) = x_{N+1} \mid x_1, \ldots, x_N\big)
\tag{2.22}
\end{equation*}

How much of the past enters the second expression classifies the process. In many complex systems the sample space itself changes along the way.

### Bernoulli processes and their counts

A process is **memoryless** if the next-step probability ignores the past; if, in addition, the distribution is the same at all times, the trials are i.i.d. and form a **Bernoulli process** (here with any finite number of outcomes). With two outcomes of probabilities $q$ and $1-q$, each sequence with $n$ successes in $N$ trials has probability $q^n(1-q)^{N-n}$, and $\binom{N}{n}$ sequences share that count. With $W$ outcomes the histogram $k$ follows the multinomial law, which answers how relative frequencies are distributed:

\begin{equation*}
\begin{aligned}
&p_{\text{bin}}(n \mid N, q) = \binom{N}{n} q^{n}(1-q)^{N-n}, \qquad \mu = Nq, \qquad \sigma^2 = Nq(1-q),\\
&P(k \mid q, N) = \frac{N!}{k_1!\,k_2!\cdots k_W!}\;q_1^{k_1}q_2^{k_2}\cdots q_W^{k_W}
\end{aligned}
\tag{2.23}
\end{equation*}

The binomial moments follow by differentiating $(1 - q + \alpha q)^N$ with respect to $\alpha$ at $\alpha = 1$.

A **Poisson process** counts independent events at a constant mean rate, such as storm arrivals in a homogeneous season or drips from a leaking tap. Cut an interval of length $\Delta t$ into $N$ slots, each holding an event with probability $\lambda/N$, so the expected count $\lambda$ (the **intensity**) does not depend on the slicing. As $N\to\infty$, $\binom{N}{n}(\lambda/N)^n \to \lambda^n/n!$ and $(1-\lambda/N)^{N-n}\to e^{-\lambda}$; counting the empty slots before the next event in the same limit gives the waiting time $\tau$:

\begin{equation*}
p_{\text{Poisson}}(n \mid \lambda) = \frac{\lambda^{n}}{n!}\,e^{-\lambda}, \qquad \mu = \sigma^2 = \lambda, \qquad p_{\text{wait}}(\tau) = \frac{\lambda}{\Delta t}\,e^{-\lambda\tau/\Delta t}
\tag{2.24}
\end{equation*}

Waiting times are exponential with mean $\Delta t/\lambda$. Clustered arrivals (storm clusters, a bus stop near the door) break the constant-rate assumption and give over-dispersed counts.

### Markov processes and detailed balance

A **Markov process** remembers only its current state. The simplest way to build one is to sum a memoryless increment process, as for a walker stepping $\pm1$ by coin tosses, whose future depends on where it is, not on how it got there. With transition probabilities $w_{ij}$ from state $j$ to $i$ per step, state probabilities follow the **master equation**, and a stationary state obeys **detailed balance** when no net probability flows between any pair of states:

\begin{equation*}
\begin{aligned}
&P\big(X_{N+1} = x \mid x_1, \ldots, x_N\big) = P\big(X_{N+1} = x \mid x_N\big), \qquad X_{t+1} = X_t + \Delta X_{t+1},\\
&P_i(t+1) - P_i(t) = \sum_{j}\big[w_{ij}P_j(t) - w_{ji}P_i(t)\big], \qquad w_{ij}P_j^{*} = w_{ji}P_i^{*}
\end{aligned}
\tag{2.25}
\end{equation*}

Equilibrium systems satisfy detailed balance; driven systems do not, as discussed below. Markov chains model information sources, are equivalent to finite-state machines and regular grammars, and underlie Einstein's random-walk theory of Brownian motion, which let him estimate molecular sizes. Walks with correlated or long-memory increments are no longer Markov.

### Path dependence and the loss of ergodicity

In a **path-dependent** process the next step depends on the history,

\begin{equation*}
P\big(X_{N+1} = x \mid x_1, \ldots, x_N\big) = f(x_1, \ldots, x_N)
\tag{2.26}
\end{equation*}

A milder class depends only on the histogram $k(x_1,\dots,x_N)$, not on the order of events, and is partly understood (Chapter 6); order-dependent processes remain hard. Such processes are often **non-ergodic**: the average along one long history differs from the average over many independent histories. For i.i.d. dice the two coincide; with symmetry breaking, early random events lock in the future, averages need not converge to a common value, and more data from one history no longer improves an estimate. Progress has been made for three families: self-reinforcing urns, processes whose sample space changes, and systems that are driven while they dissipate.

In the **Pólya urn**, a drawn ball returns with $\delta$ extra balls of its color. From $a$ red and $b$ blue balls, after $n_r$ red in $n$ draws,

\begin{equation*}
P(\text{red}) = \frac{a + \delta n_r}{a + b + \delta n}, \qquad \lim_{n\to\infty}\frac{a + \delta n_r}{a+b+\delta n} \sim \mathrm{Beta}\!\left(\frac{a}{\delta}, \frac{b}{\delta}\right)
\tag{2.27}
\end{equation*}

Each history converges, but to a random fraction: a rich-get-richer process that is path-dependent yet exactly solvable. Reinforcement with positive and negative feedback produces **multistability**, several attractors between which rare events can switch a trajectory (regime shifts, cell differentiation, lock-in to a technology or a water-management regime). Autocatalytic cycles, production networks and learning neural pathways can be modeled as networks of urns that change one another's contents.

```{code-cell} python
:tags: [hide-input]
# Polya urn: individual histories (a) and the distribution of the long-run fraction (b).
from scipy.stats import beta as beta_dist
rng = np.random.default_rng(5)
a0, b0, n_draw, runs = 2, 1, 2000, 4000
red, tot, frac = np.full(runs, float(a0)), float(a0 + b0), np.empty((n_draw, runs))
for t in range(n_draw):                    # delta = 1 extra ball per draw
    red += rng.random(runs) < red / tot
    tot += 1
    frac[t] = red / tot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.9))
for k in range(12):
    ax1.semilogx(np.arange(1, n_draw + 1), frac[:, k], color=[c1, c2, c3][k % 3], lw=1)
ax1.set_xlabel("Draw $n$"); ax1.set_ylabel("Fraction of red balls"); ax1.set_title("(a)")
ax2.hist(frac[-1], bins=30, density=True, color=c1, alpha=0.6, label="Simulation")
ax2.plot(np.linspace(0, 1, 200), beta_dist.pdf(np.linspace(0, 1, 200), a0, b0), color=c2, label="Beta(2, 1)")
ax2.set_xlabel("Fraction after 2000 draws"); ax2.set_ylabel("Density"); ax2.set_title("(b)"); ax2.legend(fontsize=9)
glue("polya_mean", float(frac[-1].mean()), display=False)
glue("polya_sd", float(frac[-1].std()), display=False)
plt.show()
```

*Figure 2.2. Pólya urn started with two red balls and one blue ball, adding one ball of the drawn color each time. (a) Each history settles quickly, but on different fractions. (b) Across 4000 histories the final fractions follow the Beta(2, 1) law of Equation (2.27), with mean {glue:text}`polya_mean:.3f` (theory 2/3) and standard deviation {glue:text}`polya_sd:.3f`. The average over histories says little about any single one.*

### Driven dissipative systems and shrinking sample spaces

Most processes on Earth, the biosphere and human activity included, are **driven** and **dissipative**: a source pushes the system away from equilibrium and a sink lets it relax, so energy (or another quantity) flows through it. Water in a heated pot convects; a drill runs only while current flows; the Earth is driven by sunlight and radiates to the roughly 3 K sky. Such through-flows produce behavior impossible in equilibrium, including convection, turbulence and fat-tailed statistics, and the underlying probabilistic dynamics breaks detailed balance (2.25): probability currents between neighboring states do not cancel.

Where do the fat tails come from? Consider how the sample space evolves. A parcel of water descends a cascade of $W$ terraces labeled by height $i = 1,\dots,W$. From terrace $i$ it can only drop lower, so its sample space shrinks to $\{1,\dots,i-1\}$ with each step: a **sample-space-reducing (SSR)** process. At the bottom it is lifted back up (the driving), which expands the sample space again. If each drop lands uniformly on a lower terrace, visits to terrace $i$ follow Zipf's law exactly; if relaxation happens only with probability $\lambda$ and otherwise the parcel is thrown to a random terrace,

\begin{equation*}
p_{\text{visit}}(i) \propto i^{-\lambda}, \qquad 0 \le \lambda \le 1
\tag{2.28}
\end{equation*}

so the balance of driving and relaxation sets the exponent. Varying how sample spaces expand and shrink yields most distributions of Section 2.4 (Chapter 3). Evolution, with innovation adding possibilities and extinction removing them, is the general case of a dynamic sample space, and self-organized critical systems such as the sandpile of Chapter 1 share the same source–sink structure.

```{code-cell} python
:tags: [hide-input]
# Sample-space-reducing process with driving, Equation (2.28); W = 1000 states, 2000 walkers in parallel.
rng = np.random.default_rng(11)
W, walkers, i_ref = 1000, 2000, np.arange(1, 1001)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for lam, col in ((1.0, c1), (0.7, c3), (0.4, c2)):
    x, counts = rng.integers(1, W + 1, walkers), np.zeros(W + 1)
    for _ in range(1500):
        relax = (rng.random(walkers) < lam) & (x > 1)
        low = np.floor(rng.random(walkers) * (x - 1)).astype(int) + 1   # uniform on 1..x-1
        x = np.where(relax, low, rng.integers(1, W + 1, walkers))       # otherwise restart anywhere
        np.add.at(counts, x, 1)
    p = counts[1:] / counts[1:].sum()
    sl = -np.polyfit(np.log(i_ref[1:300]), np.log(p[1:300]), 1)[0]
    glue(f"ssr_{int(10 * lam)}", float(sl), display=False)
    ax.loglog(i_ref, p, ".", ms=2, color=col, label=rf"$\lambda$ = {lam}: fitted exponent {sl:.2f}")
ax.set_xlabel("State $i$ (terrace height)"); ax.set_ylabel("Visiting frequency")
ax.legend(fontsize=9, markerscale=5)
plt.show()
```

*Figure 2.3. Visiting frequencies of a sample-space-reducing process with $W = 1000$ states. With pure relaxation ($\lambda = 1$) the fitted exponent is {glue:text}`ssr_10:.2f`, Zipf's law; stronger driving flattens the distribution to exponents {glue:text}`ssr_7:.2f` and {glue:text}`ssr_4:.2f`, close to $\lambda$ as Equation (2.28) predicts.*

## 2.6 Worked example

**Problem.** A gauged river reach has an unknown annual probability $\theta$ that discharge exceeds the bankfull threshold. Prior reasoning narrows it to $\theta \in \{0.02, 0.05, 0.10, 0.20\}$, judged equally likely. (a) A 30-year record has 4 exceedance years; treating years as independent Bernoulli trials, find the posterior of each candidate. (b) A further 20 years show 1 exceedance; update using the first posterior as prior. (c) With the most probable $\theta$, find the probability of at least one exceedance in the next 10 years and the mean waiting time.

**Solution.** The likelihood of $k$ exceedances in $N$ years is binomial, Equation (2.23); $\binom{N}{k}$ is common to all candidates and cancels in Bayes' rule (2.8), so the posterior is proportional to $\theta^{k}(1-\theta)^{N-k}$ times the prior, normalized over the candidates.

```{code-cell} python
theta, prior = np.array([0.02, 0.05, 0.10, 0.20]), np.full(4, 0.25)
def update(prior, k, N):
    post = theta ** k * (1 - theta) ** (N - k) * prior    # binomial likelihood x prior
    return post / post.sum()
post1 = update(prior, 4, 30)
post2 = update(post1, 1, 20)
best = theta[np.argmax(post2)]
for name, arr in (("post1", post1), ("post2", post2)):
    for t, v in zip(theta, arr):
        glue(f"we_{name}_{int(round(100 * t)):02d}", float(v), display=False)
glue("we_best", float(best), display=False)
glue("we_p10", float(1 - (1 - best) ** 10), display=False)
glue("we_wait", float(1 / best), display=False)
print("after 30 yr:", post1.round(4), "\nafter 50 yr:", post2.round(4))
```

(a) After 30 years the posteriors for $\theta = 0.02, 0.05, 0.10, 0.20$ are {glue:text}`we_post1_02:.3f`, {glue:text}`we_post1_05:.3f`, {glue:text}`we_post1_10:.3f` and {glue:text}`we_post1_20:.3f`. The sample frequency $4/30 \approx 0.13$ lies between the two upper candidates, and both keep substantial weight.

(b) After 20 more years with 1 exceedance they become {glue:text}`we_post2_02:.3f`, {glue:text}`we_post2_05:.3f`, {glue:text}`we_post2_10:.3f` and {glue:text}`we_post2_20:.3f`. The combined record (5 in 50 years) now favors $\theta =$ {glue:text}`we_best:.2f`, with about two thirds of the posterior weight; processing all 50 years at once with the uniform prior gives the same result, because sequential Bayesian updating is consistent.

(c) $P(\text{at least one in 10 yr}) = 1 - (1-\theta)^{10} =$ {glue:text}`we_p10:.3f`. Waiting times of a Bernoulli process are geometric with mean $1/\theta =$ {glue:text}`we_wait:.0f` years, the discrete analog of the exponential waiting time in (2.24); hydrologists call it the return period.

## 2.7 Key equations

- (2.1) Conversion between chances and odds.
- (2.2) Urn probabilities; hypergeometric law for drawing without replacement.
- (2.3) Kolmogorov's axioms.
- (2.4) Cumulative distribution, density and relative frequencies.
- (2.5) Expectation, sample average and variance.
- (2.6) Cumulant-generating function.
- (2.7) Same-type relation, marginalization and independence.
- (2.8) Conditional probability and Bayes' rule.
- (2.9) Weak and strong laws of large numbers.
- (2.10) Density of a sum as a convolution.
- (2.11) Central limit theorem; normal density and moments.
- (2.12) Log-normal density, mean and variance.
- (2.13) Stability, $N^{1/\alpha}$ scaling, characteristic function and tails of α-stable laws.
- (2.14) Cauchy and Lévy densities.
- (2.15) Fractional Fokker–Planck equation for Lévy processes.
- (2.16) Pareto, Zipf and Zipf–Mandelbrot laws.
- (2.17) q-exponential (Tsallis) and Student-t laws.
- (2.18) Exponential (Boltzmann) and stretched exponential laws.
- (2.19) Gumbel and Weibull laws.
- (2.20) Gamma and Gompertz laws.
- (2.21) Generalized (Lambert-W) exponential family.
- (2.22) Path probability and next-step conditional probability.
- (2.23) Binomial and multinomial distributions.
- (2.24) Poisson distribution and exponential waiting times.
- (2.25) Markov property, random walk, master equation and detailed balance.
- (2.26) Path-dependent next-step probability.
- (2.27) Pólya urn reinforcement and its Beta limit.
- (2.28) Visiting distribution of a driven sample-space-reducing process.

## 2.8 Check your understanding

1. A forecaster gives odds of 3:7 for a rain day. What are the chances, and what is the probability of a dry day?
2. Why do $q_i$ and $p_i$ satisfy the same axioms yet differ? Which one is a random variable?
3. Monthly rainfall is the sum of about ten storm depths. Why might monthly totals look roughly Gaussian while daily depths are strongly skewed, and when would this argument fail?
4. Storms arrive as a Poisson process with on average 3.2 storms per summer month. What is the probability of at least six storms in a month, and the mean waiting time in days (30-day month)?
5. A Pareto law with $\alpha = 1.5$, $x_0 = 1$ describes event sizes. Does the sample mean converge? The sample variance? What happens to sums of many events?
6. A Pólya urn starts with one red and one blue ball, $\delta = 1$. What is the distribution of the final fraction of red, and why is the urn path-dependent yet not "random forever"?

```{code-cell} python
:tags: [remove-cell]
from scipy.stats import poisson
glue("q4_p6", float(poisson.sf(5, 3.2)), display=False)
glue("q4_wait", float(30 / 3.2), display=False)
glue("q5_mean", float(1.5 / 0.5), display=False)
```

```{admonition} Answers
:class: dropdown
1. With $o = 3/7$, Equation (2.1) gives $q = o/(1+o) = 3/10$; a dry day has probability $0.7$.
2. Both are non-negative and sum to one. The probability $q_i$ is a fixed property of the random variable; the relative frequency $p_i = k_i/N$ depends on the sample and changes between experiments, so $p$ (and the histogram $k$) is a random variable.
3. The central limit theorem (2.11) pushes sums of many roughly independent terms with finite variance toward a Gaussian. It fails if storm depths are strongly dependent (clustered wet spells), if storms are few, or if depths are so heavy-tailed that their variance is infinite; then extremes dominate the sum.
4. $P(n \ge 6) = 1 - \sum_{n=0}^{5}(3.2^n/n!)e^{-3.2} =$ {glue:text}`q4_p6:.3f`. Waiting times are exponential with mean $30/3.2 =$ {glue:text}`q4_wait:.1f` days, Equation (2.24).
5. The mean $\alpha x_0/(\alpha-1) =$ {glue:text}`q5_mean:.1f` exists, so the sample mean converges, slowly. The variance is infinite ($\alpha < 2$), so the sample variance keeps growing with sample size. Sums do not approach a Gaussian; rescaled by $N^{1/\alpha} = N^{2/3}$ they approach an α-stable law with $\alpha = 1.5$.
6. Beta(1, 1), the uniform distribution on $[0,1]$. Each draw depends on all earlier draws through the urn content, but one more ball matters less and less as the urn fills, so each history converges to its own limit; the randomness is concentrated in the early draws.
```

## 2.9 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 2.
- Feller, W. (1968). *An Introduction to Probability Theory and Its Applications*, Vol. 1 (3rd ed.). Wiley.
- Newman, M. E. J. (2005). Power laws, Pareto distributions and Zipf's law. *Contemporary Physics*, 46(5), 323–351.
- Clauset, A., Shalizi, C. R., and Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review*, 51(4), 661–703.
- Corominas-Murtra, B., Hanel, R., and Thurner, S. (2015). Understanding scaling through history-dependent processes with collapsing sample space. *Proceedings of the National Academy of Sciences*, 112(17), 5348–5353.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
