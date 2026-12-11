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

# 3. Power Laws and the Origins of Scaling

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 3.
```

```{admonition} Core ideas
:class: tip
1. A relation scales when stretching its argument by a factor only multiplies its value by a factor. The only continuous solutions are power laws, so scaling and power laws are the same statement.
2. Data with fat tails must be described carefully: the underlying law, relative frequencies in natural or rank order, and the distribution of counts are different objects with related exponents.
3. There is no single limit theorem for power laws. Five mechanisms cover most cases: criticality, self-organized criticality, multiplicative growth with constraints, preferential (rich-get-richer) processes and sample-space-reducing processes.
4. Exponents should be estimated by maximum likelihood, not by straight lines on log-log paper. With a bounded sample space the estimator works for any exponent.
5. Fractals extend the notion of dimension through scaling of a measure with resolution; fractal time series are characterized by how fluctuations grow with the time lag, summarized by the Hurst exponent.
6. A few design principles of branching transport networks explain why metabolic rate grows as the 3/4 power of body mass, and with it dozens of quarter-power laws.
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

## 3.1 What it means to scale

Galileo noticed that geometry limits animal size. Mass grows with the cube of body length, $M \propto L^3$, while the strength of a bone grows with its cross-section, $S \propto R^2$. For bones to keep up with the load, $R^2 \propto L^3$, so radii must grow as $L^{3/2}$: a twice longer animal needs bones almost three times thicker, which is why elephants are built so differently from gazelles. The argument uses no physiology beyond one proportionality, and that economy is what makes scaling arguments powerful.

Formally, a function **scales** if a change of scale in its argument, $x \to \lambda x$, changes it only by a factor that depends on $\lambda$:

\begin{equation*}
f(\lambda x) = g(\lambda)\, f(x) \quad\Longrightarrow\quad f(x) = b\,x^{c}, \qquad g(\lambda) = \lambda^{c}
\tag{3.1}
\end{equation*}

where $\lambda > 0$ is the scaling factor, $g$ the scaling function, $b$ a constant and $c$ the **scaling exponent**. The power law is the only continuous solution, because (3.1) implies $g(\lambda\mu) = g(\lambda)g(\mu)$, Cauchy's multiplicative equation. An exponential does not scale: $e^{\lambda x}$ is not a constant multiple of $e^{x}$. If the relation need hold only for one fixed $\lambda$, a log-periodic modulation is also allowed,

\begin{equation*}
f(x) = x^{c}\, P\!\left(\frac{\ln x}{\ln \lambda}\right), \qquad P(u+1) = P(u)
\tag{3.2}
\end{equation*}

with $P$ any function of period one, for instance $\cos(2\pi u)$. Such wiggles on a power law have been reported before ruptures and market crashes.

Physics is full of scaling laws: Newton's gravity falls as $r^{-2}$, and the mean squared displacement of a diffusing particle grows as $t$. The renormalization group, built to understand how coupling constants change with the energy scale, became the standard tool for scaling near phase transitions. This chapter focuses instead on scaling in the *statistics* of complex systems, where distribution functions are power laws or have power-law tails (Chapter 2), unlike the Gaussian and exponential laws of simple systems built from independent parts.

## 3.2 Scaling in data, and how to tabulate it

Power-law or near-power-law statistics have been reported for the sizes of cities, earthquakes (the Gutenberg–Richter law), landslides, forest fires, rainfall event depths, river discharges, wars, wealth, citations, book and film sales, word use, blackouts and neuronal avalanches, among many others. Often only the right tail follows a power law. For many of these a plausible generating mechanism from Section 3.3 can be named, but a plausible mechanism is not a proof.

Three different distribution functions are easily confused. Suppose a system has $W$ states $i$ with values $z_i$, and $N$ observations give the histogram $k_i$:

- The **objective distribution** $q(x)$ is the true probability of each value; it is usually unknown.
- **Relative frequencies** $p_i = k_i/N$. Plotted against the value, they are in **natural order**; this works when states carry numbers (earthquake magnitudes, flood peaks). Ordered by their own size, they form the **rank-ordered distribution**, the only option when states have no numerical value (words, species, firms). For finite $N$ the two orders differ; with independent sampling both converge to $q$.
- The **frequency distribution** $\phi(n)$ counts how many states were observed exactly $n$ times. It needs no ordering of states, but it is not a power law over its whole range: it rises to a maximum and only its tail decays as a power.

If the objective distribution is $q(x) \propto x^{-\lambda}$, the frequency distribution's tail obeys

\begin{equation*}
\phi(n) \propto n^{-\alpha}, \qquad \alpha = 1 + \frac{1}{\lambda}
\tag{3.3}
\end{equation*}

so Zipf's law ($\lambda = 1$) corresponds to $\alpha = 2$. A fit of $\alpha$ must be restricted to large $n$.

## 3.3 Five routes to power laws

For independent components the central limit theorem explains the Gaussian, and the generalized limit theorem explains the fat tails of α-stable laws (Chapter 2). Correlated, path-dependent systems have no such single theorem. Deterministic systems often owe their power laws to geometry (as with Galileo's bones) or to non-linear growth: $dx/dt = \mu x^{Q}$ has the solution

\begin{equation*}
x(t) = \left[x_0^{1-Q} + (1-Q)\,\mu\, t\right]^{1/(1-Q)}
\tag{3.4}
\end{equation*}

a q-exponential with an asymptotic power law (Chapter 2), where $x_0 = x(0)$ and $\mu$ is a rate constant; $Q = 1$ recovers exponential growth. For stochastic systems five mechanisms do most of the work.

### Criticality and universality

At a **critical point** a system sits on a phase transition, such as liquid–vapor or non-magnetic–magnetic. Approaching it, local interactions build ever larger correlated regions until correlations span the system. The classic model is the **Ising model** of spins $s_i = \pm 1$ on a lattice with energy

\begin{equation*}
H = -J \sum_{\langle i,j\rangle} s_i s_j
\tag{3.5}
\end{equation*}

where $J > 0$ is the coupling and the sum runs over neighboring pairs. Low temperature favors aligned spins and a non-zero magnetization $m = \langle s_i\rangle$, the **order parameter**; high temperature randomizes spins and $m = 0$. In two and more dimensions the switch happens at a critical temperature $T_c$. With the reduced temperature $\tau = (T - T_c)/T_c$, the specific heat $C$, susceptibility $\chi$ (response of $m$ to an applied field) and correlation length $\xi$ diverge, and $m$ vanishes, as power laws whose **critical exponents** are linked by scaling relations ($d$ is the dimension):

\begin{equation*}
C \propto |\tau|^{-\alpha}, \quad m \propto (-\tau)^{\beta}, \quad \chi \propto |\tau|^{-\gamma}, \quad \xi \propto |\tau|^{-\nu}; \qquad d\,\nu = 2 - \alpha = 2\beta + \gamma
\tag{3.6}
\end{equation*}

For the two-dimensional Ising model $\alpha = 0$ (a logarithmic divergence), $\beta = 1/8$, $\gamma = 7/4$, $\nu = 1$; in three dimensions $\alpha \approx 0.11$, $\beta \approx 0.33$, $\gamma \approx 1.24$, $\nu \approx 0.63$. Both sets satisfy the scaling relations in (3.6). Mean-field theory (each spin feels only the average of its neighbors) is exact above four dimensions; the renormalization group handles lower ones.

Systems sharing one set of exponents form a **universality class**. Their behavior at the critical point is identical regardless of microscopic detail, so a crude lattice model describes a real magnet or fluid *exactly* at criticality. Such certainty that a model is right is rare in science.

**Percolation** is the simplest critical phenomenon. Occupy each site of an $L \times L$ lattice with probability $p$ and call neighboring occupied sites a cluster. Below a threshold $p_c$ clusters stay small; above it one cluster spans the lattice. On the square lattice $p_c \approx 0.593$. The size of the typical large cluster and the correlation length (the extent of clusters) diverge as

\begin{equation*}
s_{\xi} \propto |p - p_c|^{-1/\sigma}, \qquad \xi \propto |p - p_c|^{-\nu}, \qquad \sigma = \frac{1}{\nu\, d_f}
\tag{3.7}
\end{equation*}

where $d_f$ is the fractal dimension of clusters at $p_c$ (Section 3.5). In two dimensions $\nu = 4/3$, $d_f = 91/48$ and $\sigma = 36/91$: a different universality class from Ising, but the same logic. Erdős–Rényi random networks percolate at a linking probability near $1/N$ (Chapter 4). Figure 3.1 shows the transition sharpening as the lattice grows.

```{code-cell} python
:tags: [hide-input]
# Site percolation on L x L square lattices: largest-cluster fraction versus occupation probability.
from scipy import ndimage
rng = np.random.default_rng(3)
ps = np.linspace(0.40, 0.80, 41)
def largest_cluster(occ):
    lab, n = ndimage.label(occ)
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if n else np.zeros_like(occ)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.4]})
for L, reps, col in ((16, 40, c3), (64, 20, c1), (256, 6, c2)):
    frac = [np.mean([largest_cluster(rng.random((L, L)) < p).sum() for _ in range(reps)]) / L**2 for p in ps]
    axb.plot(ps, frac, "o-", ms=3, color=col, label=f"L = {L}")
glue("perc_frac_60", float(np.interp(0.60, ps, frac)), display=False)      # L = 256
axb.axvline(0.5927, color=ink2, ls="--", lw=1); axb.legend(fontsize=9)
axb.set(xlabel="Occupation probability $p$", ylabel="Largest cluster / $L^2$", title="(b) Order parameter")
occ = rng.random((128, 128)) < 0.5927                                       # one lattice at the threshold
img = np.where(largest_cluster(occ), 2, occ.astype(int))
axa.imshow(img, cmap=plt.matplotlib.colors.ListedColormap([bg, "#c9c8c3", c2]), interpolation="nearest")
axa.set(xticks=[], yticks=[], title=r"(a) $p = p_c$, largest cluster"); axa.grid(False)
plt.show()
```

*Figure 3.1. Site percolation. (a) An occupied 128 × 128 lattice at $p_c \approx 0.593$; the largest cluster (orange) is ragged, full of holes and nearly spans the lattice. (b) Fraction of sites in the largest cluster. The rise steepens with lattice size $L$ and becomes a sharp transition at $p_c$ (dashed) as $L \to \infty$; at $p = 0.60$ the largest cluster already holds {glue:text}`perc_frac_60:.2f` of the $256^2$ sites.*

### Self-organized criticality

Critical points normally require tuning a parameter. **Self-organized critical (SOC)** systems reach critical behavior by themselves: they are driven, open systems whose dynamics has the critical state as an attractor. The prototype is the Bak–Tang–Wiesenfeld sandpile. Grains are added one at a time to random cells of a grid; a cell holding $z_i \ge 4$ grains topples,

\begin{equation*}
z_i \to z_i - 4, \quad z_j \to z_j + 1 \ \text{(four neighbors } j\text{)}; \qquad P(s) \propto s^{-\tau_s}, \quad P(T) \propto T^{-\tau_T}
\tag{3.8}
\end{equation*}

which may trigger further topplings, an **avalanche**; grains leave at the edges. Once the pile has organized itself, the number of topplings $s$ and the duration $T$ of avalanches are power-law distributed, with exponents near $\tau_s \approx 1.2$–1.3 for the two-dimensional pile in numerical studies, up to a cut-off set by the system size. Two timescales matter: driving is slow (one grain at a time), relaxation is fast (an avalanche finishes before the next grain arrives). The largest avalanches span the system, so the correlation length grows with it. Tectonic stress building up and released in earthquakes, cascades of bank failures, forest fires, rainfall events, neuronal activity and extinction cascades in evolution (Chapter 5) have been interpreted this way.

### Multiplicative processes with constraints

A **multiplicative process** grows by i.i.d. positive random factors $X_s$. Its logarithm is a sum, so by the central limit theorem $\ln Y_t$ becomes Gaussian and $Y_t$ is **log-normal**:

\begin{equation*}
Y_t = X_t\, Y_{t-1} = Y_0 \prod_{s=1}^{t} X_s, \qquad p(y) = \frac{1}{y\,\sigma\sqrt{2\pi}} \exp\!\left[-\frac{(\ln y - \mu)^2}{2\sigma^2}\right]
\tag{3.9}
\end{equation*}

where $\mu$ and $\sigma^2$ are the mean and variance of $\ln Y_t$, both growing linearly in $t$. A log-normal has a heavy tail and looks straight over a decade or two on log-log axes, so it is often mistaken for a power law. Simple constraints turn it into a true one. Consider $N$ cities with populations $C_t$ growing by i.i.d. factors with no migration, and suppose the total population is fixed, so that the factors have mean one, $\mathrm{E}[X] = 1$. The complementary distribution $G_t(C) = P(C_t > C)$ evolves as

\begin{equation*}
G_{t+1}(C) = \mathrm{E}\!\left[G_t(C/X)\right] \;\xrightarrow{\;t\to\infty\;}\; G(C) = \mathrm{E}\!\left[G(C/X)\right], \qquad G(C) = a\,C^{-1}
\tag{3.10}
\end{equation*}

and the Zipf form solves the stationary equation precisely because $\mathrm{E}[X] = 1$. Keeping $Y_t$ above a floor (a reflecting lower bound) has the same effect: with $\mathrm{E}[\ln X] < 0$ the process is pushed down onto the floor and multiplicative bursts create a power-law tail $P(Y > y) \propto y^{-\kappa}$, with $\kappa$ solving $\mathrm{E}[X^{\kappa}] = 1$ (Kesten's result). Figure 3.2 contrasts the two cases.

```{code-cell} python
:tags: [hide-input]
# Multiplicative growth: free (log-normal) versus with a reflecting floor (power-law tail).
rng = np.random.default_rng(7)
n, m, s = 20000, -0.01, np.sqrt(0.02)            # ln X ~ N(m, s^2): E[X] = 1 and kappa = -2m/s^2 = 1
lg = rng.normal(m, s, (400, n)).sum(axis=0) / np.log(10)       # log10 Y after 400 free steps
y = np.ones(n)
for t in range(5000):
    y = np.maximum(y * np.exp(rng.normal(m, s, n)), 1.0)        # reflecting floor at Y = 1
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
axa.hist(lg, bins=60, density=True, color=c1, alpha=0.6, label="400 steps, no constraint")
u = np.linspace(lg.min(), lg.max(), 200)
axa.plot(u, np.exp(-(u - lg.mean())**2 / (2 * lg.var())) / np.sqrt(2 * np.pi * lg.var()), color=ink, lw=1.2,
         label="Gaussian in log Y (log-normal)")
axa.set(xlabel=r"$\log_{10} Y$", ylabel="Density", title="(a) Free growth"); axa.legend(fontsize=9)
ys = np.sort(y)[::-1]
axb.loglog(ys, np.arange(1, n + 1) / n, color=c2, lw=1.5, label="5000 steps, floor at 1")
axb.loglog(yr := np.logspace(0, 3, 10), 0.9 / yr, "--", color=ink2, lw=1, label="slope −1 (Zipf)")
tail = ys[ys > 3.0]
glue("mult_lam", float(1 + tail.size / np.log(tail / 3.0).sum()), display=False)   # MLE, Equation (3.17)
axb.set(xlabel="Y", ylabel="P(Y > y)", title="(b) Growth with a floor"); axb.legend(fontsize=9)
plt.show()
```

*Figure 3.2. Multiplicative processes with log-factors drawn from $N(-0.01, 0.02)$, so that $\mathrm{E}[X] = 1$. (a) Without constraint, $\log Y$ is Gaussian: a log-normal law whose width keeps growing. (b) With a floor at $Y = 1$ the process becomes stationary with a power-law tail of slope near $-1$ in the complementary distribution, as predicted by $\mathrm{E}[X^{\kappa}] = 1$ with $\kappa = 1$. The maximum likelihood estimate of the density exponent above $Y = 3$ is {glue:text}`mult_lam:.2f` (theory 2).*

### Preferential processes

The oldest route is **preferential**, or rich-get-richer, dynamics: the chance of an outcome is proportional to how often it has already occurred. Yule used it for the number of species per genus, Simon for word frequencies, and Barabási and Albert for networks. In the network version a new node joins at every step and links to an existing node $i$ with probability proportional to its degree $k_i$:

\begin{equation*}
\Pi(k_i) = \frac{k_i}{\sum_j k_j}, \qquad \frac{dk_i}{dt} = \frac{k_i}{2t}, \qquad k_i(t) = \left(\frac{t}{t_i}\right)^{1/2}, \qquad p(k) = \frac{2t}{t + m_0}\, k^{-3} \;\to\; 2\,k^{-3}
\tag{3.11}
\end{equation*}

The growth law uses $\sum_j k_j = 2t$ (each new link adds two link ends) and $k_i(t_i) = 1$ for a node born at time $t_i$. Birth times are uniform, so $P(k_i < k) = P(t_i > t/k^2) = 1 - t/[k^2 (t + m_0)]$, where $m_0$ is the initial number of nodes; differentiating gives $p(k)$, so degrees are power-law distributed with exponent 3 (Chapter 4 returns to this model). In **Simon's model** a text grows one word at a time: with probability $a$ the next word is new, and otherwise a previously used word is repeated with probability proportional to its current count. The rank-ordered word frequencies then follow $p_r \propto r^{-(1-a)}$, and by (3.3) the frequency distribution has exponent $1 + 1/(1-a)$; a small innovation rate gives Zipf's law. The algebra rests on ratios of Gamma functions, which behave as powers for large arguments, $\Gamma(x)/\Gamma(x+k) \sim x^{-k}$ as $x \to \infty$. The Pólya urn of Chapter 2 is another reinforcing process of this family.

### Sample-space-reducing processes

Many processes narrow their own options as they unfold: a career, a sentence, a search, a fragmenting rock. In a **sample-space-reducing (SSR)** process the set of reachable states shrinks with every step. Picture a ball hopping down a flight of $W$ stairs, landing at random on any lower step, until it reaches step 1 and is put back on top. With uniform jumps the transition probability and the resulting visit frequencies are

\begin{equation*}
p(i \mid j) = \begin{cases} \dfrac{1}{j-1} & i < j \\[4pt] 0 & \text{otherwise} \end{cases}, \qquad p_i = \sum_j p(i\mid j)\, p_j \;\Rightarrow\; p_{i+1} - p_i = -\frac{p_{i+1}}{i}, \qquad p_i \propto i^{-1}
\tag{3.12}
\end{equation*}

so Zipf's law appears without any reinforcement (treating the difference equation as $dp/di = -p/i$ gives the result, which turns out to be exact). The result is robust: if lower states are chosen with prior weights $q_i$ instead of uniformly, $p(i\mid j) = q_i/g(j-1)$ with $g(j) = \sum_{k\le j} q_k$, the visiting distribution stays $p_i \propto i^{-1}$ for a broad class of $q$. Zipf's law is an attractor of SSR dynamics.

**Driving** enters by restarting before the bottom is reached. If at each step the process relaxes with probability $\lambda$ and otherwise jumps to any state with probability $q_i$,

\begin{equation*}
p(i \mid j) = \begin{cases} \lambda\, \dfrac{q_i}{g(j-1)} + (1-\lambda)\, q_i & i < j \\[4pt] (1-\lambda)\, q_i & i \ge j > 1 \end{cases} \qquad\Rightarrow\qquad p_i \propto i^{-\lambda}
\tag{3.13}
\end{equation*}

(from state 1 the process always restarts with $q_i$), so the exponent equals the relaxation probability; $1-\lambda$ is the driving rate. Chapter 2 simulated this case. If driving depends on the current state, $\lambda = \lambda(x)$, the continuum version with uniform priors gives

\begin{equation*}
p(x) \propto \exp\!\left[-\int_1^{x} \frac{\lambda(y)}{y}\, dy\right], \qquad \lambda(x) = -x\, \frac{d}{dx} \ln p(x)
\tag{3.14}
\end{equation*}

and any distribution corresponds to a driving profile. A constant $\lambda = a$ gives the power law $x^{-a}$; $\lambda = \beta x$ the exponential $e^{-\beta x}$; $\lambda = a + \beta x$ a power law cut off exponentially (the Gamma family); $\lambda = a\beta^a x^a$ the stretched exponential $e^{-(\beta x)^a}$, with $a = 2$ the Gaussian; $\lambda = 1 - a + a(\beta x)^a$ the Weibull law; and $\lambda = 1 + (\ln x - \mu)/\sigma^2$ the log-normal. SSR processes thus link the details of driving and relaxation in a non-equilibrium system to its stationary statistics.

In a **cascading** SSR process each visited state multiplies the ball into $\mu$ balls that continue downward independently. The visiting distribution becomes

\begin{equation*}
p(i) \propto i^{-\mu}, \qquad 0 \le \mu < \infty
\tag{3.15}
\end{equation*}

so any exponent is possible; $\mu < 1$ means balls can be lost on the way. If the splitting conserves the total, $i = j_1 + \dots + j_\mu$ (energy conservation when a cosmic-ray particle fragments), the exponent becomes 2 whatever $\mu$, which matches Fermi's $E^{-2}$ spectrum.

SSR structure appears in random walks on directed acyclic networks (good search strategies eliminate options at each step and produce Zipf statistics), in fragmentation (a marked piece of a breaking stick only ever gets shorter), in sentence formation (each word restricts what can grammatically and sensibly follow, and the sentence end restarts the process, an alternative to Simon's account of word frequencies), and in innovation cascades in technological evolution (Chapter 5).

### Other routes

Exponentials observed at exponential times give power laws: if $x(t) = x_0 e^{\mu t}$ is sampled at a random time with $P(t^* > t) = e^{-\nu t}$, then $P(x^* > x) = (x/x_0)^{-\nu/\mu}$, the first law in (3.16). Miller's random typist works the same way: with $M$ equally likely letters and a space hit with probability $s$, words of length $\ell$ are exponentially rare but exponentially numerous, giving a rank-frequency law $p_r \propto r^{-\lambda}$ with $\lambda = 1 - \ln(1-s)/\ln M$, close to Zipf. Mandelbrot instead asked for a language that maximizes information per unit cost. With word costs $c_i$, average cost $C = \sum_i p_i c_i$ and Shannon entropy $S = -\sum_i p_i \ln p_i$, maximizing $S/C$ under normalization gives the second law in (3.16); an efficient code makes costs grow with the logarithm of rank, $c_i \approx c_0 \ln i$, so $p_i \propto i^{-c_0 S/C}$:

\begin{equation*}
p(x) = \frac{\nu}{\mu}\, x_0^{\nu/\mu}\, x^{-\nu/\mu - 1}, \qquad\qquad p_i \propto e^{-(S/C)\, c_i}
\tag{3.16}
\end{equation*}

## 3.4 Estimating exponents

A straight-line fit on a log-log histogram is tempting but unreliable: small values often bend away (a shoulder), the largest values are few and noisy, and binning choices change the slope. Maximum likelihood avoids these problems. For a continuous power law above $x_{\min}$ with exponent $\lambda > 1$, normalized density, log-likelihood of $N$ independent observations and its maximum are

\begin{equation*}
\begin{aligned}
p(x) &= \frac{\lambda - 1}{x_{\min}} \left(\frac{x}{x_{\min}}\right)^{-\lambda}, \qquad \ln \mathcal{L}(\lambda) = N \ln(\lambda - 1) - N \ln x_{\min} - \lambda \sum_{i=1}^{N} \ln \frac{x_i}{x_{\min}} \\
\hat\lambda &= 1 + N \left[\sum_{i=1}^{N} \ln \frac{x_i}{x_{\min}}\right]^{-1}, \qquad \sigma_{\hat\lambda} \approx \frac{\hat\lambda - 1}{\sqrt{N}}
\end{aligned}
\tag{3.17}
\end{equation*}

With a flat prior, Bayes' rule makes the posterior proportional to the likelihood, so $\hat\lambda$ follows from $d\ln\mathcal{L}/d\lambda = 0$. The standard error follows from the posterior, which is a Gamma density in $\lambda - 1$ with shape $N + 1$; its variance is $(N+1)/a^2$ with $a = \sum \ln(x_i/x_{\min})$, which is $(\hat\lambda - 1)^2/N$ for large $N$.

The restriction $\lambda > 1$ comes from normalization on an unbounded range. Real data always have a largest possible value, and on a bounded discrete sample space $x \in \{1, \dots, W\}$ any exponent is allowed:

\begin{equation*}
q(x \mid \lambda) = \frac{x^{-\lambda}}{Z(\lambda)}, \quad Z(\lambda) = \sum_{x=1}^{W} x^{-\lambda}, \qquad \sum_{i} p_i \ln x_i = \frac{1}{Z(\lambda)} \sum_{x=1}^{W} x^{-\lambda} \ln x
\tag{3.18}
\end{equation*}

The right equation is the maximum likelihood condition, obtained by minimizing the cross-entropy $H_{\times} = -\sum_i p_i \ln q(x_i\mid\lambda)$ between the observed frequencies $p_i$ and the model. It states that the sample mean of $\ln x$ must equal the model mean, and it is solved numerically for $\lambda$. The same reasoning applies to any parametric family: maximum likelihood means minimum cross-entropy.

## 3.5 Scale invariance in space and time

Symmetries compress descriptions: knowing that an object is invariant under rotations by 60° about one axis already tells us it is a hexagonal prism. Clouds, river networks, coastlines and trees have no such Euclidean symmetry, yet they look alike at different magnifications. An object is **self-similar** if a magnified part resembles the whole, and **scale-free** if it has no characteristic length. Most of physics has characteristic scales (femtometers for the strong force, meters for traffic, tens of kilometers for crustal plates); fractals generalize symmetry to the scale-free case.

### Fractal dimension

Dimension itself is a scaling exponent. If a natural measure $M$ (length, area, volume) of an object of linear size $L$ obeys

\begin{equation*}
M(\lambda L) = \lambda^{d}\, M(L)
\tag{3.19}
\end{equation*}

then $d$ is its dimension: doubling the size doubles a line, quadruples a square and multiplies a cube by eight. The Koch curve is built by replacing the middle third of every segment by two sides of an equilateral triangle, repeated forever. Each level contains 4 copies of the whole scaled by 1/3, so $4 = 3^{d}$ and $d = \ln 4/\ln 3 \approx 1.262$: more than a line, less than a plane. Its length after $n$ steps is $(4/3)^n$ and diverges. The Cantor set, the Sierpinski carpet, the Mandelbrot set and strange attractors of chaotic dynamics are other classic fractals.

To measure a dimension, cover the object with boxes of side $\varepsilon$ and count the number $N(\varepsilon)$ of boxes that contain part of it:

\begin{equation*}
N(\varepsilon) \propto \varepsilon^{-d_f}, \qquad d_f = -\lim_{\varepsilon \to 0} \frac{\ln N(\varepsilon)}{\ln \varepsilon}, \qquad \ell(\varepsilon) = N(\varepsilon)\,\varepsilon \propto \varepsilon^{\,1 - d_f}
\tag{3.20}
\end{equation*}

In practice $d_f$ is the slope of $\ln N$ against $\ln(1/\varepsilon)$ over the range where it is straight; a non-integer value marks a fractal. The last relation is Richardson's coastline effect: the measured length $\ell$ of a fractal curve grows without bound as the ruler $\varepsilon$ shrinks. Channel networks extracted from elevation models at different resolutions behave the same way.

### Fractal time series

Time series rarely have exact symmetries, but their statistics can be invariant under rescaling of time if the values are rescaled too, by a power $H$ of the time factor: the **Hurst exponent** (first relation below, with $\overset{d}{=}$ meaning equality in distribution; rescaling a sampled series means taking every $\lambda$-th value, or block averages). Fourier analysis looks for characteristic frequencies; fractal analysis instead asks how fluctuations grow with the lag. For a random walk with i.i.d. steps the mean squared displacement grows linearly, and the general form uses moments of increments:

\begin{equation*}
x_{\lambda t} \;\overset{d}{=}\; \lambda^{H}\, x_t, \qquad \left\langle (x_t - x_0)^2 \right\rangle = 2Dt, \qquad V_q(\tau) = \left\langle |x_{t+\tau} - x_t|^{q} \right\rangle_t \propto \tau^{\,q H(q)}
\tag{3.21}
\end{equation*}

where $D$ is the diffusion coefficient, $\tau$ the lag and $\langle\cdot\rangle_t$ an average over all start times. If $H$ does not depend on $q$: $H = 1/2$ indicates uncorrelated increments; $H > 1/2$ is **persistent** (a step up is more likely followed by another step up, and excursions are long); $H < 1/2$ is anti-persistent. If $H(q)$ varies with $q$, the series is **multifractal**, as found for financial returns. Hurst, sizing reservoirs for the Nile, found $H$ well above 1/2 (around 0.7 on average) in long records of river levels and other geophysical series: persistence means droughts and wet spells cluster, so a reservoir must be larger than an independent-years model suggests. Loss of scaling can also signal trouble: heartbeat intervals of healthy people scale over many timescales, those of patients with heart failure do not. Figure 3.3 shows both scaling diagnostics.

```{code-cell} python
:tags: [hide-input]
# (a) Box counting of the largest percolation cluster at p_c; (b) structure functions of fractional Brownian motion.
rng = np.random.default_rng(21)
L, eps = 512, 2 ** np.arange(0, 8)
clus = largest_cluster(rng.random((L, L)) < 0.5927)
counts = np.array([clus.reshape(L // e, e, L // e, e).any(axis=(1, 3)).sum() for e in eps])
df = -np.polyfit(np.log(eps[1:6]), np.log(counts[1:6]), 1)[0]
glue("box_df", float(df), display=False)
def fbm(n, H, rng):
    """Fractional Brownian motion by spectral synthesis: power spectrum ~ f^-(2H+1)."""
    f = np.fft.rfftfreq(2 * n)[1:]
    amp = f ** (-(2 * H + 1) / 2) * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    return np.fft.irfft(np.concatenate([[0], amp]))[:n]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
axa.loglog(eps, counts, "o", color=c2, label=f"cluster at $p_c$: $d_f$ = {df:.2f}")
axa.loglog(eps, counts[0] * eps ** -2.0, "--", color=ink2, lw=1, label="slope −2 (filled plane)")
axa.set(xlabel=r"Box size $\varepsilon$ (sites)", ylabel=r"Occupied boxes $N(\varepsilon)$", title="(a) Box counting")
lags = 2 ** np.arange(0, 11)
for H, col in ((0.3, c3), (0.5, c1), (0.8, c2)):
    x = fbm(2 ** 16, H, rng)
    V = np.array([np.mean((x[l:] - x[:-l]) ** 2) for l in lags])
    Hhat = np.polyfit(np.log(lags), np.log(V), 1)[0] / 2
    glue(f"hurst_{int(10 * H)}", float(Hhat), display=False)
    axb.loglog(lags, V / V[0], "o-", ms=3, color=col, label=f"H = {H}: estimate {Hhat:.2f}")
axb.set(xlabel=r"Lag $\tau$", ylabel=r"$V_2(\tau)\,/\,V_2(1)$", title="(b) Structure function, q = 2")
axa.legend(fontsize=9); axb.legend(fontsize=9)
plt.show()
```

*Figure 3.3. Scaling in space and time. (a) Box counting of the largest cluster of a 512 × 512 lattice at the percolation threshold gives $d_f \approx$ {glue:text}`box_df:.2f`, close to the exact $91/48 \approx 1.90$ and clearly below the value 2 of a filled region. (b) Second-order structure functions (3.21) of synthetic series with prescribed Hurst exponents. The slopes give $H \approx$ {glue:text}`hurst_3:.2f`, {glue:text}`hurst_5:.2f` and {glue:text}`hurst_8:.2f` for anti-persistent, uncorrelated and persistent increments.*

## 3.6 Quarter powers in biology

Across mammals, and with offsets from cells to whales over some twenty orders of magnitude, the metabolic rate $B$ scales with body mass $M$ as

\begin{equation*}
B \propto M^{3/4}, \qquad Y \propto M^{b/4}
\tag{3.22}
\end{equation*}

and many other traits $Y$ follow quarter powers with integer $b$: heart rate ($b = -1$), lifespan and aorta length ($b = 1$), aorta radius ($b = 3/2$). The naive surface argument (heat loss through a surface $A \propto M^{2/3}$) predicts 2/3 and fails. West, Brown and Enquist derived 3/4 from the geometry of the branching network that supplies the cells. Three principles are assumed: the network is **space-filling** (it reaches every cell); its terminal units, the capillaries, are **size-invariant** across species; and it minimizes the **energy** needed to pump blood.

Number the levels $k = 0$ (aorta) to $k = N$ (capillaries). Each tube splits into $n$ daughters, so level $k$ has $N_k = n^k$ tubes of radius $r_k$ and length $l_k$, and define $\beta = r_{k+1}/r_k$ and $\gamma = l_{k+1}/l_k$, constant across levels for a self-similar network. Blood is incompressible and conserved, so the flow $\dot Q_0 = N_k \pi r_k^2 \bar u_k$ is the same at every level; with capillary radius and velocity fixed, $B \propto \dot Q_0 \propto n^{N}$. Space filling requires each tube to serve a volume of order $l_k^3$ that is shared among its daughters, $N_k l_k^3 \approx N_{k+1} l_{k+1}^3$, so $\gamma = n^{-1/3}$. Non-elastic tubes that preserve the cross-sectional area at branchings give $\pi r_k^2 = n\pi r_{k+1}^2$, so $\beta = n^{-1/2}$ (the full energy-minimization argument with pulsatile flow gives this for the large vessels). The blood volume is a geometric series (summed using $n\beta^2\gamma = n^{-1/3} < 1$), and it is proportional to body mass, so $(\beta^2\gamma)^{-N} \propto M$, or $N = \ln(M/M_0)/\ln(\beta^{-2}\gamma^{-1})$ with $M_0$ a reference mass:

\begin{equation*}
\begin{aligned}
V_b &= \sum_{k=0}^{N} N_k \pi r_k^2 l_k = \pi r_N^2 l_N\, n^{N} \sum_{k=0}^{N} \left(n\beta^2\gamma\right)^{k-N} \approx \frac{\pi r_N^2 l_N\,(\beta^2\gamma)^{-N}}{1 - n\beta^2\gamma} \\
B &\propto n^{N} = \left(\frac{M}{M_0}\right)^{a}, \qquad a = \frac{\ln n}{\ln(\beta^{-2}\gamma^{-1})} = \frac{\ln n}{\ln n + \tfrac{1}{3}\ln n} = \frac{3}{4}
\end{aligned}
\tag{3.23}
\end{equation*}

 The other laws follow at once: the aorta radius $r_0 = \beta^{-N} r_N = n^{N/2} r_N \propto M^{3/8}$, its length $l_0 = n^{N/3} l_N \propto M^{1/4}$, and the number of capillaries $\propto M^{3/4}$. Similar reasoning for the lung predicts the respiratory exponents, mostly within a few hundredths of observed values. Like Galileo's bones, a handful of geometric constraints explains a large body of data.

## 3.7 Worked example

Peaks-over-threshold discharges at a gauge are often heavy-tailed. Take $N = 80$ independent flood peaks above $x_{\min} = 500$ m³ s⁻¹, generated here from a Pareto law with density exponent $\lambda = 3.2$. (a) Estimate $\lambda$ and its standard error with (3.17). (b) Estimate the probability that a peak above the threshold exceeds 2000 m³ s⁻¹. (c) For a bounded discrete variable, 5000 observations of integers between 1 and $W = 1000$ drawn from $q \propto x^{-0.7}$ (an exponent below 1, impossible on an unbounded range), estimate $\lambda$ from (3.18).

```{code-cell} python
:tags: [remove-cell]
from scipy.optimize import brentq
rng = np.random.default_rng(6)
N, xmin, lam_true = 80, 500.0, 3.2
x = xmin * (1 - rng.random(N)) ** (-1 / (lam_true - 1))         # inverse-CDF sampling of a Pareto law
a = np.log(x / xmin).sum(); lam = 1 + N / a                     # Equation (3.17)
xs = np.arange(1, 1001); q = xs ** -0.7 / (xs ** -0.7).sum()     # bounded case, W = 1000
mean_log = np.log(rng.choice(xs, size=5000, p=q)).mean()
cond = lambda l: (xs ** -l * np.log(xs)).sum() / (xs ** -l).sum() - mean_log   # Equation (3.18)
for name, val in (("sumlog", a), ("lam", lam), ("se", (lam - 1) / np.sqrt(N)), ("xmax", x.max()),
                  ("p2000", 4 ** -(lam - 1)), ("p2000_true", 4 ** -(lam_true - 1)),
                  ("meanlog", mean_log), ("lam_bounded", brentq(cond, -2, 5))):
    glue(f"we_{name}", float(val), display=False)
```

(a) The sum of the log-ratios is $\sum \ln(x_i/x_{\min}) =$ {glue:text}`we_sumlog:.1f`, so $\hat\lambda = 1 + 80/${glue:text}`we_sumlog:.1f` $=$ {glue:text}`we_lam:.2f`, with standard error $(\hat\lambda - 1)/\sqrt{80} =$ {glue:text}`we_se:.2f`. The true value 3.2 lies within about one standard error. No histogram or binning was needed, and the largest peak ({glue:text}`we_xmax:.0f` m³ s⁻¹) carries no more weight than any other observation.

(b) The fitted law gives $P(X > x) = (x/x_{\min})^{-(\hat\lambda - 1)}$, so $P(X > 2000) = 4^{-(\hat\lambda-1)} =$ {glue:text}`we_p2000:.3f` (true value {glue:text}`we_p2000_true:.3f`). Exceedance probabilities in the far tail are very sensitive to the exponent: an error of 0.25 in $\lambda$ changes this probability by about 40%. Frequency analysis of floods is treated in [Statistical Hydrology](https://hydroclimatol.com/statistical-hydrology/).

(c) The sample mean of $\ln x$ is {glue:text}`we_meanlog:.3f`. Solving (3.18) numerically gives $\hat\lambda =$ {glue:text}`we_lam_bounded:.3f`, close to the true 0.7. The continuous estimator (3.17) would be meaningless here, because it presumes $\lambda > 1$.

## 3.8 Key equations

- (3.1)–(3.2) Scaling relation, its power-law solution, and log-periodic solutions for one fixed factor.
- (3.3) Tail exponent of the frequency distribution, $\alpha = 1 + 1/\lambda$.
- (3.4) q-exponential solution of non-linear growth.
- (3.5)–(3.6) Ising Hamiltonian; critical exponents and their scaling relations.
- (3.7) Percolation: cluster size and correlation length near $p_c$.
- (3.8) Sandpile toppling rule and avalanche-size and duration laws.
- (3.9) Multiplicative process and the log-normal law.
- (3.10) Stationary size distribution of constrained multiplicative growth (Zipf).
- (3.11) Preferential attachment, degree growth and $p(k) \propto k^{-3}$.
- (3.12)–(3.13) Sample-space-reducing process (Zipf's law) and its driven version ($p_i \propto i^{-\lambda}$).
- (3.14) State-dependent driving and the resulting distribution.
- (3.15) Cascading SSR process.
- (3.16) Power laws from exponentials sampled at exponential times, and from information-cost optimization.
- (3.17) Maximum likelihood exponent and standard error ($\lambda > 1$).
- (3.18) Maximum likelihood condition for any exponent on a bounded sample space.
- (3.19)–(3.20) Dimension as a scaling exponent; box counting and ruler-dependent length.
- (3.21) Self-similarity of time series (Hurst exponent), mean squared displacement and structure functions.
- (3.22) Allometric quarter-power laws.
- (3.23) Blood volume of a branching network and the 3/4 exponent.

## 3.9 Check your understanding

1. Show that $f(x) = e^{-x/x_0}$ does not satisfy (3.1), whereas $f(x) = x^{-2}\,[2 + \cos(2\pi \ln x/\ln 3)]$ satisfies it for $\lambda = 3$ but not for $\lambda = 2$.
2. A river-like fractal curve is built by replacing each straight segment by 5 segments, each one third as long. What is its dimension, and by what factor does its measured length change when the ruler is shortened from 90 m to 10 m?
3. Fifty landslide areas above $x_{\min} = 1000$ m² give $\sum \ln(x_i/x_{\min}) = 25$. Estimate the density exponent and its standard error. What is the exponent of the complementary (exceedance) distribution?
4. A driven SSR process relaxes with probability $\lambda = 0.6$ at each step. What is the exponent of its visiting distribution, and what tail exponent should a frequency-distribution plot of the visits show?
5. For annual discharges the lag-$\tau$ variance of the cumulative departures from the mean grows as $\tau^{1.5}$. What is $H$, what does it mean for multi-year droughts, and why would reservoir design based on independent years be unsafe?
6. By the 3/4 law, how do the total metabolic rate and the metabolic rate per kilogram change when body mass increases 16-fold? How does heart rate change?

```{admonition} Answers
:class: dropdown
1. $e^{-\lambda x/x_0}/e^{-x/x_0} = e^{-(\lambda-1)x/x_0}$ depends on $x$, so no factor $g(\lambda)$ exists. For the second function, $\ln(3x) = \ln x + \ln 3$ shifts the cosine argument by exactly $2\pi$, so $f(3x) = 3^{-2} f(x)$; with $\lambda = 2$ the shift is $2\pi \ln 2/\ln 3$ and the bracket changes, so (3.1) fails. This is the log-periodic case (3.2).
2. $d = \ln 5/\ln 3 \approx 1.465$. By (3.20), $\ell \propto \varepsilon^{1-d}$; shortening the ruler 9-fold multiplies the length by $9^{d-1} \approx 2.78$.
3. $\hat\lambda = 1 + 50/25 = 3$, $\sigma \approx 2/\sqrt{50} \approx 0.28$. The exceedance probability $P(X > x) \propto x^{-(\lambda - 1)}$ has exponent about 2.
4. $p_i \propto i^{-0.6}$ by (3.13). By (3.3) the frequency distribution has tail exponent $1 + 1/0.6 \approx 2.67$.
5. $V_2 \propto \tau^{2H}$, so $2H = 1.5$ and $H = 0.75$: persistent. Dry years tend to follow dry years, so cumulative deficits grow faster than $\sqrt{\tau}$, and multi-year droughts are longer and deeper than for independent years. Storage sized with $H = 1/2$ would be too small; this is the Hurst phenomenon.
6. $16^{3/4} = 8$: total metabolic rate rises 8-fold, while the rate per kilogram scales as $M^{-1/4}$ and halves ($16^{-1/4} = 0.5$). Heart rate also scales as $M^{-1/4}$ and halves.
```

## 3.10 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 3.
- Bak, P., Tang, C., and Wiesenfeld, K. (1987). Self-organized criticality: An explanation of the 1/f noise. *Physical Review Letters*, 59(4), 381–384.
- Stauffer, D., and Aharony, A. (1994). *Introduction to Percolation Theory* (2nd ed.). Taylor & Francis.
- West, G. B., Brown, J. H., and Enquist, B. J. (1997). A general model for the origin of allometric scaling laws in biology. *Science*, 276(5309), 122–126.
- Clauset, A., Shalizi, C. R., and Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review*, 51(4), 661–703.
- Rodríguez-Iturbe, I., and Rinaldo, A. (1997). *Fractal River Basins: Chance and Self-Organization*. Cambridge University Press.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
