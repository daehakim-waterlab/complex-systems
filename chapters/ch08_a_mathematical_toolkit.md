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

# 8. A Mathematical Toolkit

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 8.
```

```{admonition} Core ideas
:class: tip
1. Step functions and deltas (Heaviside, Dirac, Kronecker) express switching, point sources and index selection in compact form.
2. The Lambert-W function inverts $w e^{w}$. It is needed whenever generalized logarithms are inverted and whenever growth is delayed.
3. The Gamma function extends the factorial; its incomplete versions build the $(c,d)$-entropy and the chi-squared distribution.
4. Deformed factorials and multinomials count sequences of path-dependent processes, and generalized logarithms link entropies to the distributions that maximize them.
5. Stirling's formula and the power-law form of the exponential are the two approximations used most often in the earlier chapters.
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

## 8.1 Steps and spikes

The **Heaviside step function** switches on at the origin, and the **Dirac delta** is the idealized spike whose integral is that step. The delta is not an ordinary function but the limit of ever narrower, ever taller unit-area pulses, for example Gaussians or boxes:

\begin{equation*}
\Theta(x) = \begin{cases} 0, & x < 0\\ 1, & x \ge 0 \end{cases}, \qquad
\delta(x) = \lim_{\sigma \to 0}\frac{e^{-x^2/(2\sigma^2)}}{\sqrt{2\pi}\,\sigma} = \lim_{n\to\infty} n\left[\Theta\!\left(x + \tfrac{1}{2n}\right) - \Theta\!\left(x - \tfrac{1}{2n}\right)\right],
\tag{8.1}
\end{equation*}

where $\sigma$ is the width of the Gaussian and $1/n$ the width of the box. Whatever sequence is used, the limit has unit area and picks out the value of a smooth function $f$ where its argument vanishes:

\begin{equation*}
\int_{-\infty}^{\infty}\delta(x)\,dx = 1, \qquad \int_{-\infty}^{\infty} f(x)\,\delta(x - a)\,dx = f(a), \qquad \Theta(x) = \int_{-\infty}^{x}\delta(y)\,dy, \qquad \delta(ax) = \frac{\delta(x)}{|a|}.
\tag{8.2}
\end{equation*}

The **Kronecker delta** is its discrete counterpart, the entries of the identity matrix, and it collapses sums the way the Dirac delta collapses integrals:

\begin{equation*}
\delta_{ij} = \begin{cases} 1, & i = j\\ 0, & i \ne j \end{cases}, \qquad \sum_{j} a_j\,\delta_{ij} = a_i .
\tag{8.3}
\end{equation*}

In hydrology the same objects appear as an instantaneous unit input (a delta pulse of rainfall whose response is the unit hydrograph) and a sudden permanent change (a step, whose response is the S-curve).

## 8.2 The Lambert-W function

Lambert's **W function** inverts $w \mapsto w e^{w}$, that is, it solves

\begin{equation*}
x = W(x)\, e^{W(x)} .
\tag{8.4}
\end{equation*}

For real $x$ there are two real branches (Figure 8.1a). The principal branch $W_0$, with $W_0 \ge -1$, is defined for $x \ge -1/e$, passes through $W_0(0) = 0$ and grows roughly like $\ln x - \ln\ln x$ for large $x$; for small $|x|$, $W_0(x) \approx x - x^2$. The lower branch $W_{-1}$, with $W_{-1} \le -1$, is defined on $-1/e \le x < 0$ and falls from $-1$ at $x = -1/e$ to $-\infty$ as $x \to 0^-$. Elsewhere the solutions are complex. Two uses recur in this book. First, the inverse of $y = x\ln x$ is $x = e^{W(y)} = y/W(y)$, which is why Lambert-W appears when generalized logarithms are inverted (Chapter 6). Second, it solves linear equations with a delay $\tau$:

\begin{equation*}
\frac{dx(t)}{dt} = a\,x(t - \tau) \quad\Rightarrow\quad x(t) = \exp\!\left[\frac{W(a\tau)}{\tau}\,t\right], \qquad \frac{dW}{dx} = \frac{W(x)}{x\,[1 + W(x)]} .
\tag{8.5}
\end{equation*}

Substitution confirms the solution: the growth rate $\kappa = W(a\tau)/\tau$ must satisfy $\kappa = a e^{-\kappa\tau}$, which is (8.4) with $x = a\tau$. For $\tau \to 0$, $W(a\tau)/\tau \to a$ and the ordinary exponential returns.

## 8.3 The Gamma family and the chi-squared law

The **Gamma function** extends the factorial beyond the integers, and the **incomplete Gamma functions** split its integral at a point $x$:

\begin{equation*}
\Gamma(z) = \int_0^\infty t^{z-1}e^{-t}\,dt, \qquad \Gamma(n) = (n-1)!, \qquad \Gamma(z + 1) = z\,\Gamma(z), \qquad \Gamma\!\left(\tfrac12\right) = \sqrt{\pi},
\tag{8.6}
\end{equation*}

\begin{equation*}
\Gamma(a, x) = \int_x^\infty t^{a-1}e^{-t}\,dt, \qquad \gamma(a, x) = \int_0^x t^{a-1}e^{-t}\,dt, \qquad \Gamma(a,x) + \gamma(a,x) = \Gamma(a),
\tag{8.7}
\end{equation*}

where $n$ is a positive integer. Useful special values are $\Gamma(1,x) = e^{-x}$ and $\Gamma(2,x) = (1+x)e^{-x}$; integration by parts gives $\Gamma(a+1,x) = a\,\Gamma(a,x) + x^a e^{-x}$. The upper function $\Gamma(a,x)$ builds the $(c,d)$-entropy of Chapter 6. For large $n$, $\Gamma(n)/\Gamma(n+k) \approx n^{-k}$.

If $X_1, \ldots, X_N$ are independent standard normal variables, the sum of their squares has the **chi-squared distribution** with $N$ degrees of freedom:

\begin{equation*}
Q = \sum_{i=1}^{N} X_i^2, \qquad
p_{\chi^2}(x\mid N) = \frac{x^{N/2-1}e^{-x/2}}{2^{N/2}\,\Gamma(N/2)} \ (x > 0), \qquad
F_{\chi^2}(x\mid N) = \frac{\gamma(N/2,\ x/2)}{\Gamma(N/2)},
\tag{8.8}
\end{equation*}

with mean $N$ and variance $2N$; the density is zero for $x \le 0$. It underlies goodness-of-fit tests and confidence intervals for variances, for example when testing whether flood peaks follow a fitted distribution ([Statistical Hydrology](https://hydroclimatol.com/statistical-hydrology/)).

## 8.4 Deformed factorials, multinomials and generalized logarithms

Path-dependent processes (Chapter 6) need generalized counting. A **deformed factorial** replaces the factors $n$ by a positive, increasing function $u(n)$, and a **deformed multinomial** combines such factorials with a continuous increasing map $T$ with $T(0) = 0$ and $T(1) = 1$:

\begin{equation*}
N!_u = \prod_{n=1}^{N} u(n), \qquad M_{u,T}(k) = \frac{N!_u}{\prod_{i=1}^{W}\big\lfloor N\,T(k_i/N)\big\rfloor!_u},
\tag{8.9}
\end{equation*}

where $k = (k_1,\ldots,k_W)$ is a histogram with $\sum_i k_i = N$ and $\lfloor\cdot\rfloor$ rounds down. With $u(n) = n$ and $T(z) = z$ these are the ordinary factorial and multinomial coefficient.

For a trace-form entropy $S = \sum_i g(p_i)$ satisfying axioms SK1–SK3 of Chapter 6 ($g$ continuous, concave, $g(0) = 0$), the **generalized logarithm** is the negative derivative of $g$, rescaled to match the ordinary logarithm at 1. Its inverse, the generalized exponential, gives the distributions that maximize $S$:

\begin{equation*}
\Lambda(x) \propto -\frac{dg(x)}{dx}, \quad \Lambda(1) = 0, \quad \Lambda'(1) = 1, \qquad
\ln_q x = \frac{x^{1-q} - 1}{1-q}, \qquad e_q(x) = \big[1 + (1-q)x\big]_+^{\frac{1}{1-q}} ,
\tag{8.10}
\end{equation*}

where the q-logarithm $\ln_q$ and q-exponential $e_q$ are the pair belonging to Tsallis entropy and $[\,\cdot\,]_+ = \max(\cdot, 0)$. For $g(x) = -x\ln x + x$, $\Lambda(x) = \ln x$ exactly; both q-functions reduce to $\ln$ and $\exp$ as $q \to 1$.

## 8.5 Linear correlation

The **Pearson correlation coefficient** measures the strength of a linear relation between two random variables, and its sample version is computed from $N$ pairs $(x_i, y_i)$:

\begin{equation*}
\rho_{XY} = \frac{\big\langle (X - \mu_X)(Y - \mu_Y)\big\rangle}{\sigma_X\,\sigma_Y}, \qquad
r_{xy} = \frac{\sum_{i=1}^{N}(x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_{i=1}^{N}(x_i - \bar x)^2}\,\sqrt{\sum_{i=1}^{N}(y_i - \bar y)^2}},
\tag{8.11}
\end{equation*}

where $\langle\cdot\rangle$ is the expectation, $\mu$ and $\sigma$ are means and standard deviations, and $\bar x$, $\bar y$ sample means. It lies in $[-1, 1]$: $+1$ for a perfect increasing line, $-1$ for a perfect decreasing one, and 0 for no linear relation (which does not exclude a nonlinear one). Affine changes of units $X \to a + bX$, $Y \to c + dY$ leave it unchanged when $b$ and $d$ have the same sign and flip its sign otherwise.

## 8.6 Two approximations

**Stirling's formula** approximates factorials of large numbers; it turns logarithms of multinomial coefficients into the Shannon entropy (Chapter 6):

\begin{equation*}
\ln n! = n\ln n - n + O(\ln n), \qquad n! \approx \sqrt{2\pi n}\left(\frac{n}{e}\right)^{n}.
\tag{8.12}
\end{equation*}

The first form follows from $\ln n! = \sum_{k=1}^{n}\ln k \approx \int_1^n \ln x\,dx$; the second adds the leading correction and is already accurate to about 1% at $n = 10$ (Figure 8.1b).

The **exponential as a limit of powers** connects exponentials with power laws:

\begin{equation*}
e^{x} = \lim_{n\to\infty}\left(1 + \frac{x}{n}\right)^{n} \approx \left(1 + \frac{x}{n}\right)^{n} \quad (n \gg |x|),
\tag{8.13}
\end{equation*}

so for large but finite $n$ an exponential is well approximated by a power function. Setting $1 - q = 1/n$ shows that the right-hand side is exactly the q-exponential of (8.10): an exponential is a q-exponential with $q \to 1$, and a q-exponential with $q$ close to 1 looks exponential until its argument becomes comparable with $n$.

```{code-cell} python
:tags: [hide-input]
# Lambert-W branches and the accuracy of Stirling's formula.
from scipy.special import lambertw, gammaln
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
x0 = -1 / np.e + np.logspace(-8, np.log10(5 + 1 / np.e), 400); x1 = -1 / np.e + np.logspace(-8, np.log10(1 / np.e - 1e-4), 400)
axa.plot(x0, lambertw(x0, 0).real, color=c1, lw=1.8, label="$W_0$")
axa.plot(x1, lambertw(x1, -1).real, color=c2, lw=1.8, label="$W_{-1}$")
axa.axvline(-1 / np.e, color=ink2, ls=":", lw=1); axa.axhline(-1, color=ink2, ls=":", lw=1)
axa.set(xlim=(-0.6, 5), ylim=(-6, 2), xlabel="$x$", ylabel="$W(x)$", title="(a) Real branches of Lambert-W"); axa.legend()
n = np.arange(1, 101); exact = gammaln(n + 1)
err1 = (exact - (n * np.log(n) - n)) / exact
err2 = np.abs(np.exp(0.5 * np.log(2 * np.pi * n) + n * np.log(n) - n - exact) - 1)
axb.plot(n[1:], err1[1:], color=c1, lw=1.8, label=r"$n\ln n - n$ (relative error of $\ln n!$)")
axb.plot(n, err2, color=c2, lw=1.8, label=r"$\sqrt{2\pi n}\,(n/e)^n$ (relative error of $n!$)")
axb.plot(n, 1 / (12 * n), color=ink2, ls="--", lw=1, label="$1/(12n)$")
axb.set(xscale="log", yscale="log", xlabel="$n$", ylabel="Relative error", title="(b) Stirling's formula"); axb.legend(fontsize=8)
glue("st_e10", float(100 * err2[9]), display=False); glue("st_l10", float(100 * err1[9]), display=False)
plt.show()
```

*Figure 8.1. (a) The two real branches of the Lambert-W function meet at $x = -1/e$, $W = -1$ (dotted lines): $W_0$ continues to all positive $x$, while $W_{-1}$ is confined to $-1/e \le x < 0$ and diverges as $x \to 0$. (b) The crude form $n\ln n - n$ still misses $\ln n!$ by {glue:text}`st_l10:.0f`% at $n = 10$, because the neglected $O(\ln n)$ term decays slowly, whereas the form with $\sqrt{2\pi n}$ is off by only {glue:text}`st_e10:.2f`% and its error falls as $1/(12n)$.*

## 8.7 Key equations

- (8.1)–(8.2) Heaviside step, Dirac delta as a limit, and the sifting, integral and scaling properties.
- (8.3) Kronecker delta.
- (8.4)–(8.5) Lambert-W definition; solution of a delay equation and derivative of $W$.
- (8.6)–(8.7) Gamma function and the upper and lower incomplete Gamma functions.
- (8.8) Chi-squared density and distribution function.
- (8.9) Deformed factorial and deformed multinomial.
- (8.10) Generalized logarithm; q-logarithm and q-exponential.
- (8.11) Pearson correlation coefficient, population and sample.
- (8.12) Stirling's formula.
- (8.13) The exponential as a limit of powers.

## 8.8 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 8.
- Abramowitz, M., and Stegun, I. A. (Eds.) (1964). *Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables*. National Bureau of Standards.
- Corless, R. M., Gonnet, G. H., Hare, D. E. G., Jeffrey, D. J., and Knuth, D. E. (1996). On the Lambert W function. *Advances in Computational Mathematics*, 5, 329–359.
- Tsallis, C. (2009). *Introduction to Nonextensive Statistical Mechanics: Approaching a Complex World*. Springer.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
