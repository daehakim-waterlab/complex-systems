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

# 6. Entropy and Information Beyond Equilibrium

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 6.
```

```{admonition} Core ideas
:class: tip
1. "Entropy" names three different things: an extensive thermodynamic quantity that counts microstates, the rate at which a source produces information, and the functional maximized to infer the most likely distribution. For independent, multinomial processes all three reduce to $-\sum_i p_i \ln p_i$.
2. The Shannon–Khinchin axioms single out this formula. Their fourth axiom (how entropies of subsystems compose) is what encodes ergodicity, and it is the axiom that path-dependent, driven and strongly interacting systems break.
3. Keeping only the first three axioms leaves a two-parameter family, the $(c,d)$-entropy. The exponents $c$ and $d$ describe how the maximal entropy scales with the number of states and sort all trace-form entropies into equivalence classes; Boltzmann–Gibbs–Shannon is $(1,1)$ and Tsallis entropy is $(q,0)$.
4. Maximizing a $(c,d)$-entropy gives Lambert-W (generalized) exponentials, which contain exponentials, power laws and stretched exponentials as special cases.
5. If entropy must be extensive, the way the number of states $W(N)$ grows with system size fixes $c$ and $d$. Subexponential growth means most degrees of freedom are frozen, as in ageing walks or systems whose active elements live on a boundary.
6. For some path-dependent processes the probability of a histogram still factorizes into a (deformed) multiplicity and a constraint term, so a maximum entropy principle survives. For a reinforcing urn and for a process whose options shrink as it runs, the extensive, information and maximum entropy functionals are all different.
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

## 6.1 One word, three quantities

Entropy enters science through three doors. In **physics** it counts: a macrostate (temperature, pressure) is compatible with a huge number of microstates (positions and momenta), and the logarithm of that **multiplicity** links the two levels. In **information theory** it measures how much a source of symbols surprises us, which sets how short a lossless code can be and how fast a noisy channel can carry messages. In **statistical inference** it is the functional whose maximum, under constraints known from data, gives the most likely distribution; Jaynes made this **maximum entropy principle** a general tool detached from physics. Shannon reportedly took the name from von Neumann's advice that nobody really knows what entropy is, and the shared name has caused confusion ever since.

For **simple** systems the three coincide. Many entropies can be written in **trace form**,

\begin{equation*}
S = \sum_{i=1}^{W} g(p_i), \qquad S_{\text{BGS}} = -k\sum_{i=1}^{W} p_i \ln p_i ,
\tag{6.1}
\end{equation*}

where $p_i$ is the probability (or relative frequency) of state $i$ among $W$ states, $g$ is a function of one probability, and $k > 0$ fixes the units ($k = 1$ gives nats, $k = 1/\ln 2$ bits). The second expression, with $g(p) = -p\ln p$, is the **Boltzmann–Gibbs–Shannon (BGS)** formula. "Simple" means weakly interacting, undriven physical systems; sources that emit independent symbols and are ergodic; and inference problems governed by multinomial statistics.

Complex systems are none of these: they are driven, out of equilibrium, path dependent and usually non-ergodic. Out of equilibrium, thermodynamic entropy depends on how a state was reached; for non-stationary sources the information rate is not defined in the classical way; and for history-dependent processes the classical maximum entropy principle predicts wrong distributions. Two strategies remain. One can cut a system into parts that are nearly simple and reassemble the results, which rarely works, or one can adapt the entropy functionals themselves so that they stay correct. This chapter takes the second route. Its message is that once the statistics stops being multinomial, the three faces part ways and become three different functionals, each still derivable from first principles. The payoff is a classification of systems into equivalence classes, a route to fat-tailed distributions, and inference for path-dependent processes.

## 6.2 Entropy in physics: counting microstates

Clausius introduced thermodynamic entropy through $dS = \delta Q/T$, where $\delta Q$ is heat added reversibly (J) and $T$ the absolute temperature (K). It is an exact differential (path independent between equilibrium states), it is additive over independent parts, and it does not decrease in a closed system. In the Gibbs relation $dU = T\,dS - p\,dV$, with internal energy $U$ (J), pressure $p$ (Pa) and volume $V$ (m³), $U$ and $V$ double when two identical systems are joined while $T$ and $p$ stay the same. Entropy must therefore double as well, otherwise the heat term $T\,dS$ would become negligible in large systems. Entropy in thermodynamics is **extensive**.

Statistical mechanics defines $\sigma = \ln \Delta\Gamma$, the logarithm of the accessible phase-space volume $\Delta\Gamma$ at fixed energy. If all $W$ microstates are equally likely, $p_i = 1/W$, and the BGS formula becomes Boltzmann's entropy (written in this form by Planck),

\begin{equation*}
S_{B} = k_B \ln W, \qquad S_{\text{TD}} = k_B\,\sigma ,
\tag{6.2}
\end{equation*}

where $k_B = 1.380649\times10^{-23}$ J K⁻¹ is the Boltzmann constant. The second form says that Clausius' entropy is $k_B$ times the statistical one. Two independent systems with $\Delta\Gamma_1$ and $\Delta\Gamma_2$ states have $\Delta\Gamma_1\Delta\Gamma_2$ joint states, so $\sigma$ adds. Equilibrium is identified with the most probable macrostate, which for large systems is so sharply peaked that averages can be replaced by values in the most probable configuration; the maximum of $\sigma$ is then the second law in statistical form (individual trajectories may still fluctuate downward).

### Additivity is not extensivity

Combining systems is less innocent than it looks. When two ideal gases touch, the joint states are simply all pairs. When strongly interacting systems merge, new interactions open some states and close others, and the result may depend on the interface. Let $W_A$, $W_B$ and $W_{AB}$ be the numbers of states of two systems and of their combination. A quantity $X$ that depends on the number of states is

\begin{equation*}
\text{extensive if}\quad X(W_{AB}) = X(W_A) + X(W_B), \qquad \text{additive if}\quad X(W_A W_B) = X(W_A) + X(W_B).
\tag{6.3}
\end{equation*}

Additivity is a property of a function (the logarithm has it); extensivity is a property of how a system's phase space grows. They coincide only when $W_{AB} = W_A W_B$, which means exponential growth of phase space with the number of elements. Many complex systems have $W_{AB} < W_A W_B$ (subexponential growth), and then the distinction matters (Section 6.7).

### Temperature, work and the Boltzmann distribution

Let $\sigma(U, x_\nu, N_i)$ depend on energy, external parameters $x_\nu$ (volume, magnetization) and particle numbers $N_i$. Two subsystems that exchange only energy maximize $\sigma_A + \sigma_B$ at fixed $U_A + U_B$, which requires equal derivatives. This defines the **fundamental temperature** $\tau$ and the first law:

\begin{equation*}
\frac{1}{\tau} = \frac{\partial \sigma}{\partial U}, \qquad \tau = k_B T = \frac{1}{\beta}, \qquad dU = \tau\, d\sigma - p\, dV + \sum_i \mu_i\, dN_i ,
\tag{6.4}
\end{equation*}

where $\tau$ is in joules, $\beta$ is the inverse temperature (J⁻¹) and $\mu_i$ the chemical potentials (J). With fixed particle numbers the two terms are heat, $\delta Q = \tau\,d\sigma$, and work, $\delta W = -p\,dV$, so $dU = \delta Q + \delta W$.

If state $i$ has energy $E_i$ and the mean energy is known to be $U$, maximizing BGS entropy with Lagrange multipliers $\alpha$ (normalization) and $\beta$ (mean energy),

\begin{equation*}
\Phi = -\sum_i p_i \ln p_i - \alpha\Big(\sum_i p_i - 1\Big) - \beta\Big(\sum_i p_i E_i - U\Big)
\;\Rightarrow\; p_i = \frac{e^{-\beta E_i}}{Z}, \quad Z = \sum_i e^{-\beta E_i}, \quad F = U - TS = -\frac{1}{\beta}\ln Z ,
\tag{6.5}
\end{equation*}

gives the **Boltzmann distribution**, with partition function $Z$ and Helmholtz free energy $F$ (J). The recipe generalizes: differentiate $g$, which for BGS gives (up to sign and a constant) the logarithm, then invert that function to obtain the distribution. For other entropies the negative derivative of $g$ is a **generalized logarithm**, and its inverse is the distribution (Section 6.6).

Many other entropies exist. Two common ones are the quantum **von Neumann** entropy of a density operator $\rho$ with eigenvalues $\lambda_i$, and the **Rényi** entropy of order $\alpha$:

\begin{equation*}
S_{\text{vN}} = -\operatorname{tr}(\rho \ln \rho) = -\sum_i \lambda_i \ln \lambda_i, \qquad S_\alpha = \frac{1}{1-\alpha}\ln \sum_i p_i^{\alpha} \quad (\alpha \ge 0,\ \alpha \neq 1).
\tag{6.6}
\end{equation*}

The von Neumann form is trace form in the eigenbasis; the Rényi form is not, because a logarithm acts on the sum.

## 6.3 Entropy as information

Compare a fair coin with a coin that shows heads 99% of the time. Before tossing, the first is far more uncertain, and each outcome tells us more. Shannon's measure averages the **surprise** or self-information $I_i = -\ln p_i$, which is large for rare outcomes:

\begin{equation*}
S_S = -\sum_{i=1}^{W} p_i \ln p_i, \qquad S(AB) = S(A) + S(B\mid A), \qquad S(B \mid A) = -\sum_{k} p_k \sum_{l} p(l\mid k)\ln p(l\mid k) \le S(B).
\tag{6.7}
\end{equation*}

In bits, the fair coin carries 1 bit and the biased coin about 0.08 bits. Three properties make $S_S$ a sensible uncertainty measure: it vanishes when one outcome is certain (using $x\ln x \to 0$); it is largest, $\ln W$, for equally likely outcomes; and for two experiments it adds, exactly for independent ones ($p(k,l) = p_k q_l$) and through the **conditional entropy** $S(B\mid A)$ for dependent ones. Knowing $A$ can only reduce the uncertainty about $B$; equality holds only for independence. Information gained equals uncertainty removed.

### Sources, codes and channels

Shannon pictured a source whose message is encoded, sent through a channel that corrupts some symbols with probability $p_{\text{err}}$, and decoded at the receiver. Two theorems fix the limits. The **source coding theorem** says that $N$ independent symbols from a source with entropy $S$ can be compressed into about $N S$ bits with vanishing risk of loss, and not fewer; uniquely decodable prefix (Huffman-type) codes approach this bound. The **noisy channel coding theorem** says that every channel has a **capacity** $C$: if the source's information rate is below $C$, codes exist that make the decoding error arbitrarily small, and above $C$ a minimal error rate is unavoidable. For a binary symmetric channel that flips bits with probability $\varepsilon$, $C = 1 - H_2(\varepsilon)$ bits per use, where $H_2(\varepsilon) = -\varepsilon\log_2\varepsilon - (1-\varepsilon)\log_2(1-\varepsilon)$. The theorem proves existence, not construction; practical codes still fall short of the bound.

A source is modeled as a **finite-state machine**: a directed multigraph whose nodes are internal states and whose links emit letters, so the letters it emits form a Markov chain governed by $p(i\mid j)$, the probability of $i$ following $j$. The process is **ergodic** if relative frequencies $k_i/N$ converge in probability to fixed marginal probabilities $q_i$ (a law of large numbers). In practice a Markov chain qualifies when a stationary distribution with all entries positive exists; non-stationary chains, and chains that get trapped in a corner of their state space, are not. Shannon entropy measures the information production of a source only if it is **Markov and ergodic**, with stationary marginals. Then

\begin{equation*}
q_i = \sum_j p(i\mid j)\, q_j, \qquad
S_{\text{ER}}(x(N)) = -\frac{1}{N}\ln p\big(x(N)\big) \;\xrightarrow{N\to\infty}\; h = -\sum_j q_j \sum_i p(i\mid j)\ln p(i\mid j),
\tag{6.8}
\end{equation*}

where $x(N) = (x_1,\ldots,x_N)$ is an emitted sequence, $S_{\text{ER}}$ its **entropy rate** (the code length per symbol of the shortest lossless code) and $h$ the conditional entropy averaged over the stationary distribution. For an i.i.d. source $h$ reduces to $S_S$ of the marginals. Figure 6.1 shows the difference for a wet–dry day sequence: the persistence of weather makes each day less surprising than the marginal frequencies suggest.

```{code-cell} python
:tags: [hide-input]
# Two-state Markov chain of dry (0) and wet (1) days: block entropies versus the entropy rate.
rng = np.random.default_rng(6)
P = np.array([[0.80, 0.20], [0.35, 0.65]])     # rows: from dry, from wet; columns: to dry, to wet
q = np.array([P[1, 0], P[0, 1]]) / (P[0, 1] + P[1, 0])          # stationary distribution
h = -np.sum(q[:, None] * P * np.log2(P)); H1 = -np.sum(q * np.log2(q))
N = 200_000; u = rng.random(N); x = np.zeros(N, int)
for n in range(1, N): x[n] = 1 if u[n] < P[x[n - 1], 1] else 0
ns = np.arange(1, 13); Hn = []
for n in ns:                                                   # empirical entropy of n-day blocks
    code = sum(x[j:N - n + 1 + j] << (n - 1 - j) for j in range(n))   # block as a binary number
    f = np.bincount(code); f = f[f > 0] / f.sum(); Hn.append(-np.sum(f * np.log2(f)))
Hn = np.array(Hn)
glue("mk_h", float(h), display=False); glue("mk_H1", float(H1), display=False); glue("mk_wet", float(q[1]), display=False); glue("mk_h12", float(Hn[-1] / 12), display=False)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(ns, Hn / ns, "o-", color=c1, label="block entropy per day, $H_n/n$")
ax.plot(ns[1:], np.diff(Hn), "s-", color=c2, label="increment $H_n - H_{n-1}$")
ax.axhline(H1, color=ink2, ls=":", label="entropy of marginal frequencies")
ax.axhline(h, color=c3, ls="--", label="entropy rate $h$, Eq. (6.8)")
ax.set(xlabel="Block length $n$ (days)", ylabel="Bits per day", ylim=(0.75, 0.98)); ax.legend(fontsize=9)
plt.show()
```

*Figure 6.1. Information produced by a simulated sequence of 200 000 dry and wet days (wet after dry with probability 0.20, wet after wet 0.65). The marginal wet-day frequency is {glue:text}`mk_wet:.3f`, which alone would suggest {glue:text}`mk_H1:.3f` bits per day. Because days are correlated, the entropy of blocks grows more slowly: the increments settle at once on the entropy rate $h$ = {glue:text}`mk_h:.3f` bits, while the block average approaches it only as $1/n$ ({glue:text}`mk_h12:.3f` bits at $n = 12$).*

### The Shannon–Khinchin axioms

Shannon listed requirements for an information measure, and Khinchin made them rigorous and added one. For a probabilistic system with $W$ states, the **Shannon–Khinchin (SK) axioms** are:

- **SK1 (continuity):** $S(p_1,\ldots,p_W)$ is continuous and depends on the probabilities only.
- **SK2 (maximality):** $S$ is largest for the uniform distribution $p_i = 1/W$.
- **SK3 (expandability):** adding a state of probability zero changes nothing, $S(p_1,\ldots,p_W) = S(p_1,\ldots,p_W,0)$.
- **SK4 (composition):** $S(AB) = S(A) + S(B\mid A)$, which reduces to $S(A) + S(B)$ for independent systems.

The **uniqueness theorem** states that the only functional satisfying all four is $S = -k\sum_i p_i \ln p_i$ with $k > 0$. For trace-form entropies the first three axioms translate into simple conditions on $g$ in (6.1): SK1 makes $g$ continuous, SK2 makes it concave, and SK3 requires $g(0) = 0$. SK4 is the one with dynamical content. Its conditional entropy is exactly what a Markov chain produces per step (6.8), and it declares all ways of realizing the same stationary distribution informationally equivalent. Classical information theory is, in this sense, the theory of ergodic, stationary Markov sources.

## 6.4 Entropy as inference: the maximum entropy principle

Statistical inference runs backward, from data to the process that produced them. Besides Bayesian and maximum likelihood methods, the maximum entropy principle answers a specific question: which histogram is a process most likely to produce? The argument is purely combinatorial (it goes back to Wallis and was popularized by Jaynes). Toss a possibly biased coin $N$ times, or more generally draw $N$ independent symbols from $W$ states with prior probabilities $q = (q_1,\ldots,q_W)$. Every sequence with histogram $k = (k_1,\ldots,k_W)$ has the same probability, and there are as many of them as the multinomial coefficient says:

\begin{equation*}
P(k\mid q) = \underbrace{\frac{N!}{k_1!\,k_2!\cdots k_W!}}_{M(k)}\;\underbrace{\prod_{i=1}^{W} q_i^{k_i}}_{G(k\mid q)} ,
\tag{6.9}
\end{equation*}

a product of a **multiplicity** $M(k)$ that knows nothing about $q$ and a **constraint term** $G(k\mid q)$ that contains all of $q$. Taking logarithms, dividing by $N$ and writing $p_i = k_i/N$:

\begin{equation*}
\underbrace{\frac{1}{N}\ln P(k\mid q)}_{-\text{relative entropy}} = \underbrace{\frac{1}{N}\ln M(k)}_{\text{entropy}} + \underbrace{\frac{1}{N}\ln G(k\mid q)}_{-\text{cross-entropy}}, \qquad
\frac{1}{N}\ln M(k) \approx -\sum_{i=1}^W p_i \ln p_i ,
\tag{6.10}
\end{equation*}

where the approximation uses Stirling's formula (Chapter 8) for large $N$. In words: $\sum_i p_i\ln(p_i/q_i) = -\sum_i p_i\ln q_i - \left(-\sum_i p_i \ln p_i\right)$, the Kullback–Leibler divergence equals cross-entropy minus Shannon entropy. The log of the multinomial count, per degree of freedom, *is* the BGS formula; Boltzmann's counting reappears without any physics. Writing the priors as $q_i = e^{-\alpha - \beta\varepsilon_i}$, with $\varepsilon_i$ an "energy" of state $i$, turns the cross-entropy into constraints,

\begin{equation*}
\frac{1}{N}\ln P(k\mid q) = -\sum_i p_i\ln p_i - \alpha\sum_i p_i - \beta\sum_i p_i\varepsilon_i, \qquad
0 = \frac{\partial}{\partial p_i}\Big[\ldots\Big] \;\Rightarrow\; p_i^{*} = e^{-1-\alpha-\beta\varepsilon_i},
\tag{6.11}
\end{equation*}

and maximizing gives the most likely distribution $p^*$ (the constant $-1$ is absorbed into $\alpha$). Further moments enter as further multipliers. The general lesson: **whenever $P(k\mid q)$ splits into a $q$-free multiplicity times a constraint term, entropy maximization is justified**, with entropy equal to the scaled logarithm of the multiplicity.

### Where the classical concept stops

For processes built on independent draws (ideal gases, i.i.d. or Markov ergodic sources, multinomial sampling) the three notions collapse into one formula,

\begin{equation*}
S_{B} = S_{S} = S_{\text{MEP}} = -\sum_{i=1}^W p_i \ln p_i ,
\tag{6.12}
\end{equation*}

because in each case the underlying statistics is multinomial and $\ln[N!/\prod_i k_i!] \approx -N\sum_i p_i \ln p_i$. Nothing guarantees this degeneracy once the statistics is not multinomial: when elements interact strongly, when sources have long memory, or when the probability of the next event depends on the history of earlier ones.

## 6.5 Dropping the composition axiom

Most complex systems evolve, remember their past, depend on the order of events, and carry long-range interactions that co-evolve with the states (Chapter 5). Such systems are not finite-state machines, multinomial statistics does not apply, and they are generally non-ergodic. A driven system is a useful image: the faster it is pushed, the smaller the part of its phase-space neighborhood it can sample, so different ways of reaching the same state are no longer equivalent, and SK4 fails. Decisions under time pressure are a social analogue. The strategy of this section is to keep SK1–SK3, which remain reasonable for most systems, drop SK4, and ask what entropies are left. To keep the mathematics manageable we also assume trace form, (6.1); Section 6.8 shows that trace form arises naturally anyway.

### Two scaling laws

The only freedom left is the function $g$, which must be continuous, concave and zero at zero. Evaluate the entropy at its maximum, the uniform distribution, $S_g(W) = W g(1/W)$, and ask how it responds when the number of states changes. Two limits exist for every admissible $g$:

\begin{equation*}
\lim_{W\to\infty}\frac{S_g(\lambda W)}{S_g(W)} = \lambda^{1-c}, \qquad
\lim_{W\to\infty}\frac{S_g\!\left(W^{1+a}\right)}{S_g(W)\,W^{a(1-c)}} = (1+a)^{d},
\tag{6.13}
\end{equation*}

with $0 < c \le 1$ and real $d$, for any $\lambda > 0$ and $a > 0$. The proof is short. Define $f(z) = \lim_{x\to 0} g(zx)/g(x)$; inserting $g(bx)$ in numerator and denominator gives $f(ab) = f(a)f(b)$, whose only continuous solutions are powers (Chapter 3), $f(z) = z^c$. Since $g(0) = 0$ we need $c > 0$, and concavity forces $c \le 1$ ($c > 1$ violates SK2, $c \le 0$ violates SK3). Repeating the trick on the correction term, $h_c(a) = \lim_{x \to 0} g(x^{1+a})/(x^{ac}g(x))$, gives a second multiplicative equation and $h_c(a) = (1+a)^d$. For $c = 1$ concavity requires $d \ge 0$; for $c < 1$, $d$ may be negative. The exponent $c$ captures the leading behavior, and $d$ is an independent first correction (higher corrections can be defined in the same way). Every system that obeys SK1–SK3 is thus labeled by a pair $(c,d)$, and systems with the same pair form an **equivalence class**.

### The $(c,d)$-entropy

A function of $p$ that realizes every admissible pair is the **$(c,d)$-entropy** (Hanel and Thurner), built on the upper incomplete Gamma function $\Gamma(a, x) = \int_x^\infty t^{a-1}e^{-t}\,dt$:

\begin{equation*}
S_{c,d,r}[p] = r A^{-d} e^{A}\sum_{i=1}^{W}\Gamma\!\left(1+d,\ A - c\ln p_i\right) - r c, \qquad A = \frac{c\,d\,r}{1-(1-c)r},
\tag{6.14}
\end{equation*}

where $r > 0$ is a free constant subject to $r < 1/(1-c)$ for $d > 0$, $r = 1/(1-c)$ for $d = 0$ and $r > 1/(1-c)$ for $d < 0$. Different $r$ give asymptotically equivalent entropies; $r$ only affects finite-size behavior. For $d > 0$ the choice $r = 1/(1 - c + cd)$ gives $A = 1$ and the compact form

\begin{equation*}
S_{c,d}[p] = \frac{e\sum_{i}\Gamma\!\left(1+d,\ 1-c\ln p_i\right) - c}{1-c+cd},
\tag{6.15}
\end{equation*}

and for $d < 0$ a convenient choice is $r = e^{-d}/(1-c)$. The representation is not unique: $\sum_i p_i\,[\ln(1/p_i)]^{d}$-type functions also satisfy (6.13), but they lose concavity in parts of the parameter plane, notably near $d = 0$. Three special cases recover known entropies, each up to an irrelevant additive constant or rescaling:

\begin{equation*}
\begin{aligned}
(c,d) = (1,1):&\quad S_{1,1} = -\sum_i p_i\ln p_i + 1 &&\text{(BGS)},\\
(c,d) = (q,0):&\quad S_{q,0} = \frac{1-\sum_i p_i^{\,q}}{q-1} + 1 &&\text{(Tsallis)},\\
(c,d) = (1,d>0):&\quad S_{1,d} = \frac{e\sum_i \Gamma(1+d,\ 1-\ln p_i) - 1}{d} &&\text{(Anteneodo–Plastino)}.
\end{aligned}
\tag{6.16}
\end{equation*}

The first uses $\Gamma(2,x) = (1+x)e^{-x}$ and the second $\Gamma(1,x) = e^{-x}$. **Tsallis entropy** can be motivated by replacing $\ln x$ with the q-logarithm $\ln_q x = (x^{1-q}-1)/(1-q)$, which is sometimes criticized as introducing a fitting parameter. The derivation here shows instead that it is the natural entropy of an entire class of systems that keep SK1–SK3 and break SK4; maximized under constraints it yields q-exponentials with power-law tails (Chapter 2). The third case, introduced for stretched exponential distributions, reduces for $d = 2$ to a mixture of $-\sum p\ln p$ and $\sum p(\ln p)^2$ terms in which the squared term dominates for large $W$.

## 6.6 Equivalence classes and generalized exponentials

The exponents of any given entropy follow from (6.13). For BGS, $g(x) = -x\ln x$ gives $f(z) = z$ and $h(a) = 1 + a$, so $(c,d) = (1,1)$. For Tsallis entropy with $q < 1$, $f(z) = z^q$ and $h = 1$, so $(c,d) = (q,0)$. Running through the entropies proposed over half a century (Tsallis with $q > 1$, Kaniadakis, Abe, Sharma–Mittal, Curado, an exponential entropy, Ubriaco, Shafee and others) shows that many of them share exponents. Tsallis entropy with $q > 1$ and Curado's entropy, for example, both fall in class $(1,0)$, while Kaniadakis' $\kappa$-entropy joins the Tsallis class $(1-\kappa, 0)$. Two trace-form entropies are equivalent whenever $\lim_{x\to0^+} g_A(x)/g_B(x)$ is a finite positive constant, because the constant cancels in the scaling ratios; in particular any rescaling $g_B(x) = \mu\, g_A(\lambda x)$ stays in the same class. The classification is not limited to trace form. For the Rényi entropy (6.6) the analysis of $G\!\left(\sum_i g(p_i)\right)$ with $G = \ln(\cdot)/(1-\alpha)$ and $g(x) = x^\alpha$ gives $(c,d) = (1,1)$, the same as BGS. That is expected, since Rényi entropy is additive for independent systems.

### Generalized logarithms and their inverses

For a trace-form entropy the **generalized logarithm** is the negative derivative of $g$, rescaled so that it behaves like $\ln$ at 1, and the distribution is its inverse evaluated at minus the constraint terms:

\begin{equation*}
\Lambda(x) \propto -\frac{dg(x)}{dx}, \quad \Lambda(1) = 0,\ \Lambda'(1) = 1; \qquad
\Lambda_{c,d,r}(x) = r\left[1 - x^{c-1}\left(1 - \frac{1-(1-c)r}{r\,d}\ln x\right)^{d}\right].
\tag{6.17}
\end{equation*}

Rescalings $g(x)\to a\,g(bx)$ enforce the normalization without changing the class. Inverting (6.17) requires the Lambert-W function $W_k$, the inverse of $w e^{w}$ (Chapter 8). The result is the **generalized (Lambert-W) exponential**, the same family met in Chapter 2:

\begin{equation*}
\mathcal{E}_{c,d,r}(x) = \exp\!\left\{-\frac{d}{1-c}\Big[W_k\!\Big(B\,(1 - x/r)^{1/d}\Big) - W_k(B)\Big]\right\}, \qquad
B = \frac{(1-c)r}{1-(1-c)r}\exp\!\left[\frac{(1-c)r}{1-(1-c)r}\right],
\tag{6.18}
\end{equation*}

with branch $k = 0$ for $d \ge 0$ and $k = -1$ for $d < 0$. Maximizing $S_{c,d,r}$ under constraints gives $p(x) = \mathcal{E}_{c,d,r}(-x)$, where $x$ collects the constraint terms (for instance $\alpha + \beta\varepsilon$). The limits work out as follows:

\begin{equation*}
p_{1,1}(x) = e^{-x}, \qquad
p_{c,0}(x) = \big[1 + (1-c)x\big]^{-\frac{1}{1-c}}, \qquad
p_{1,d}(x) = \exp\!\left\{-d\,r\left[\left(1 + \frac{x}{r}\right)^{1/d} - 1\right]\right\}.
\tag{6.19}
\end{equation*}

For $(1,1)$ one uses $W_0(z) \approx z$ for small arguments; for $d \to 0$ with $r = 1/(1-c)$ the generalized logarithm becomes $(x^{c-1} - 1)/(c-1) = \ln_{2-c} x$, whose inverse is a q-exponential with $q = 2 - c$ and a power-law tail of exponent $1/(1-c)$; and for $c \to 1$ the small-argument expansion of $W_0$ yields a stretched exponential with stretching exponent $1/d$. All other pairs give genuine Lambert-W exponentials. Their tails are dominated by $c$, with $d$ acting as a slow, logarithmic correction that bends the log–log curve slightly upward ($d < 0$) or downward ($d > 0$). Over many decades they are practically indistinguishable from pure power laws, so a fitted "power law" in data may well be a Lambert-W exponential.

In short, giving up SK4 buys a two-number classification, explains the zoo of proposed entropies as a few classes with identical tails within each class, and puts power laws on an axiomatic footing. Some processes break more than SK4; the urn and staircase processes of Section 6.9 are examples.

## 6.7 Phase-space growth and extensive entropy

For non-physical processes there is no thermodynamic equation that demands extensivity, but for physical systems there is (Section 6.2). Suppose a system of $N$ elements has $W(N)$ effectively occupied states, increasing with $N$. **Extensivity** requires the maximal entropy to grow linearly with size,

\begin{equation*}
S_g\big(W(N)\big) = W(N)\, g\!\left(\frac{1}{W(N)}\right) = \phi N ,
\tag{6.20}
\end{equation*}

with a positive constant $\phi$. Differentiating (6.20) with respect to $N$ and using the scaling laws (6.13), which imply $g'(x) \approx c\,g(x)/x$ for small $x$, yields the exponents directly from the phase-space growth:

\begin{equation*}
\frac{1}{1-c} = \lim_{N\to\infty} N\,\frac{W'(N)}{W(N)}, \qquad
d = \lim_{N\to\infty} \ln W(N)\left[\frac{W(N)}{N\,W'(N)} + c - 1\right],
\tag{6.21}
\end{equation*}

where $W' = dW/dN$. Inverting the extensivity condition gives the growth law belonging to a class, $W(N) \approx 1/\mathcal{E}_{c,d,r}(-\phi c N)$, a Lambert-W exponential in $N$ that is subexponential whenever $(c,d) \ne (1,1)$. Three cases show how (6.21) works:

- **Exponential growth**, $W = e^{N}$: $N W'/W = N \to \infty$, so $c = 1$, and $d = N\cdot(1/N) = 1$. Class $(1,1)$: BGS entropy. Independent elements always land here.
- **Power-law growth**, $W = N^{b}$: $N W'/W = b$, so $c = 1 - 1/b$, and $d = 0$. Class $(1-1/b, 0)$: Tsallis entropy.
- **Stretched exponential growth**, $W = \exp(\lambda N^{\gamma})$ with $0 < \gamma < 1$: $c = 1$ and $d = 1/\gamma$. Class $(1, 1/\gamma)$: Anteneodo–Plastino entropy.

Constraints are the usual cause of slow growth. Toss $N$ coins and $W = 2^N$. Now add the rule that once tails appears, all later coins must show tails: the only allowed sequences are some heads followed by tails, and $W = N + 1$. A single rule turned exponential growth into linear growth.

### Ageing walks, clubs and black holes

An **ageing random walk** moves up or down, but after a decision at step $t$ it must keep going in that direction for $\lceil t^{\beta}\rceil$ steps, with $0 \le \beta < 1$. Decisions become rarer as the walk ages: their number grows as $k(t) \propto t^{1-\beta}$, the walk becomes ever more persistent (and superdiffusive), and the number of possible paths is $W(t) = 2^{k(t)}$, a stretched exponential. By (6.21) its extensive entropy is in class $(1, 1/(1-\beta))$. Figure 6.2 computes $W$ exactly and confirms that BGS entropy per step dies away while the $(c,d)$-entropy per step levels off.

A social example is a **join-a-club** spin model. Members hold binary opinions, a newcomer must befriend a fixed fraction of current members, and members align with the majority of their friends at an energy cost for dissent. Fixing the energy per member pins the number $n_+$ of dissenting spins. If the network grows at constant connectancy (each newcomer links to a fixed fraction of all members), $n_+$ stays constant, $W = \binom{N}{n_+} \sim N^{n_+}$ grows as a power, and the class is $(1 - 1/n_+, 0)$, a Tsallis entropy. If instead each newcomer makes a fixed number of friends, $n_+$ grows in proportion to $N$, $W$ grows exponentially, and BGS applies. How the network grows decides which entropy is extensive.

A more speculative case is a **black hole**, whose Bekenstein–Hawking entropy is proportional to the horizon area, $S_{\text{BH}} = k_B A/(4\ell_P^2)$ with $\ell_P = \sqrt{\hbar G/c_0^3}$ the Planck length ($c_0$ the speed of light). If the number of particles scales with the volume, $N \propto R^3$, but the number of states scales exponentially with the area, $\ln W \propto R^2 \propto N^{2/3}$, then $\gamma = 2/3$ and the class is $(1, 3/2)$. The physics is unproven; the point is that whenever the active elements live on a lower-dimensional subset, phase space grows as a stretched exponential.

```{code-cell} python
:tags: [hide-input]
# Phase-space growth W(N) and per-element entropies: coins, constrained coins and ageing random walks.
xg, wg = np.polynomial.laguerre.laggauss(60)        # e^x Gamma(a, x) = int_0^inf (x+t)^(a-1) e^-t dt
def S1d(L, d):                                       # (1,d)-entropy (6.16) at the uniform distribution, L = ln W
    return (np.sum(wg * (1 + L[:, None] + xg) ** d, axis=1) - 1) / d
def decisions(Nmax, beta):                           # number of free decisions of an ageing walk up to step N
    t, times = 1, []
    while t <= Nmax:
        times.append(t); t += int(np.ceil(t ** beta))
    return np.searchsorted(np.array(times), np.arange(Nmax + 1), side="right")
Ns = np.unique(np.logspace(1, 6, 40).astype(int))
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
axa.plot(Ns, Ns * np.log(2), color=ink2, lw=1.6, label="free coins, $W = 2^N$")
axa.plot(Ns, np.log(Ns + 1), color=ink2, ls=":", lw=1.6, label="constrained coins, $W = N+1$")
ratio = {}
for beta, col in zip((0.3, 0.5, 0.7), (c1, c2, c3)):
    L = decisions(10**6, beta)[Ns] * np.log(2); d = 1 / (1 - beta)
    axa.plot(Ns, L, color=col, label=rf"ageing walk, $\beta$ = {beta}")
    axb.plot(Ns, S1d(L, d) / Ns, color=col, label=rf"$S_{{1,{d:.2f}}}/N$, $\beta$ = {beta}")
    axb.plot(Ns, (L + 1) / Ns, color=col, ls="--", lw=1)
    i3 = np.searchsorted(Ns, 1000); ratio[beta] = (S1d(L, d) / Ns)[i3] / (S1d(L, d) / Ns)[-1]
glue("aw_bgs_end", float((L[-1] + 1) / Ns[-1]), display=False); glue("aw_ratio5", float(ratio[0.5]), display=False)
axa.set(xscale="log", yscale="log", xlabel="System size $N$ (steps)", ylabel=r"$\ln W(N)$", title="(a) Phase-space growth"); axa.legend(fontsize=8)
axb.set(xscale="log", yscale="log", xlabel="System size $N$ (steps)", ylabel="Entropy per element", title="(b) Which entropy is extensive?")
axb.legend(fontsize=8, title="dashed: BGS $(\\ln W + 1)/N$", title_fontsize=8)
plt.show()
```

*Figure 6.2. (a) Logarithm of the number of possible paths for $N$ free coins (slope 1 on log–log axes), for coins constrained to stay tails once tails appears (logarithmic), and for ageing random walks with $\beta$ = 0.3, 0.5, 0.7, whose slopes $1-\beta$ mark stretched exponential growth. (b) Entropy per element at the uniform distribution. BGS entropy (dashed) per step falls by orders of magnitude, to {glue:text}`aw_bgs_end:.1e` for $\beta$ = 0.7 at $N = 10^6$, so it is not extensive. The $(1, 1/(1-\beta))$-entropy per step changes only slowly: for $\beta$ = 0.5 it changes by a factor of {glue:text}`aw_ratio5:.2f` over the last three decades, the residual drift coming from finite-size corrections.*

### What subexponential growth means

Exponential growth of phase space means BGS statistics. Subexponential growth means that $W(N)/e^{N} \to 0$: compared with independent elements, phase space shrinks to a vanishing fraction, effectively to a point or a set of measure zero. Most elements are then frozen by constraints and only a small, active fraction runs the statistics. Two cautions apply. First, an extensive entropy tells us how phase space grows; apart from the BGS case it is usually the wrong functional to maximize when distributions are wanted (Section 6.9). Second, the natural candidates are systems where surfaces matter: sandpile-like critical systems, magnets with domain walls or vortices, and **anomalous diffusion** in porous media, described by a nonlinear Fokker–Planck equation,

\begin{equation*}
\frac{\partial\, p(x,t)^{\mu}}{\partial t} = -\frac{\partial}{\partial x}\Big[F(x)\,p(x,t)^{\mu}\Big] + \frac{D}{2}\frac{\partial^2}{\partial x^2}\Big[p(x,t)^{\nu}\Big], \qquad F(x) = k_1 - k_2 x ,
\tag{6.22}
\end{equation*}

where $p$ is a probability density (m⁻¹), $F$ a linear drift force (m s⁻¹), $D$ a diffusion coefficient and $\mu, \nu, k_2 > 0$. Its solutions are q-Gaussians with $q = 1 + \mu - \nu$. Proteins diffusing in cells and oil moving through sandstone are examples, and the porous medium equation behind unconfined groundwater flow ([Physical Hydrology](https://hydroclimatol.com/physical-hydrology/)) belongs to the same nonlinear family, with compactly supported spreading solutions.

## 6.8 Inference for processes with memory

For multinomial processes the order of events does not matter: any permutation of a sequence is equally likely. Path dependence breaks this symmetry. Two sequences with the same histogram may then have different probabilities, so $P(k\mid q)$ no longer splits into "number of sequences" times "probability of each", multiplicity loses its meaning, and with it Boltzmann's entropy. In general one must then work with path statistics. Remarkably, for a class of simple path-dependent processes the histogram probability can still be split into a deformed count of sequences times a term that holds the priors, and then entropy maximization works again.

SK1 demands that entropy depend on $p = k/N$ alone, so the remaining dependence on $N$ must be removed with a scaling function $\phi(N)$ (for multinomial processes, $\phi = N$). If $P(k\mid q) = M(k)\,G(k\mid q)$,

\begin{equation*}
\frac{1}{\phi(N)}\ln P(k\mid q) = \underbrace{\frac{1}{\phi(N)}\ln M(k)}_{\text{generalized entropy } S(p)} + \underbrace{\frac{1}{\phi(N)}\ln G(k\mid q)}_{-\text{generalized cross-entropy}},
\tag{6.23}
\end{equation*}

and again cross-entropy equals entropy plus relative entropy. The most likely histogram minimizes the generalized relative entropy under normalization. Its derivative is a finite difference, $\ln P(k - e_i\mid q) - \ln P(k\mid q)$, where $e_i$ is the unit vector of state $i$. Expanding the vector of these differences in a basis whose first coordinate does not depend on $q$ separates entropy (first coordinate) from constraints (the others). A theorem (Hanel, Corominas-Murtra and Thurner) gives sufficient conditions: if a basis built from **deformed multinomials** can be found whose first coordinate is normalized and becomes a nonzero constant at the most likely histogram, then $P$ factorizes as $M_{u,T}(k)\,G_{u,T}(k\mid q)$ and the maximum entropy principle holds with $S = \ln M_{u,T}/\phi(N)$. Whether entropy maximization applies thus becomes a geometric question about the process. The deformed factorial and multinomial (Chapter 8) are

\begin{equation*}
N!_u = \prod_{n=1}^{N} u(n), \qquad M_{u,T}(k) = \frac{N!_u}{\prod_{i}\big\lfloor N\,T(k_i/N)\big\rfloor!_u},
\tag{6.24}
\end{equation*}

with $u$ positive and increasing and $T$ increasing from $T(0) = 0$ to $T(1) = 1$. Replacing sums by integrals for large $N$,

\begin{equation*}
S(p) = -\sum_{i=1}^{W}\int_0^{p_i} dz\; T'(z)\,\frac{N}{\phi(N)}\ln u\big(N T(z)\big),
\tag{6.25}
\end{equation*}

which is automatically of trace form. Requiring that it be a proper entropy (its generalized logarithm satisfies $\Lambda(1) = 0$, $\Lambda'(1) = 1$ up to rescaling) leads, after separating variables (separation constant $\nu$), to $u(y) = \lambda^{(y^{\nu})}$ with $\lambda > 1$ and $\phi(N) = N^{1+\nu}$. All resulting entropies are $(c,d)$-entropies. For the simplest choice $T(z) = z$ one obtains, up to an affine rescaling,

\begin{equation*}
S(p) = \frac{1 - \sum_i p_i^{\,Q}}{Q-1}, \qquad Q = 1 + \nu, \qquad p_i^{*} = \big[1 - (1-Q)(\alpha + \beta\varepsilon_i)\big]^{\frac{1}{1-Q}},
\tag{6.26}
\end{equation*}

a Tsallis-type entropy (any power $T(z) = z^\kappa$ gives the same), whose maximization with one constraint gives the q-exponential $p^*$ with multipliers $\alpha$, $\beta$ and equally spaced levels $\varepsilon_i = i - 1$. In general the most likely distribution has to be found self-consistently, because the basis coordinates depend on $p^*$.

An example is a self-reinforcing walk over $W$ states in which the chance of the next state $i$ is its prior $q_i$ times a factor $\prod_{j>i} f(k_j)$, $f(x) = \lambda^{(x^\nu)}$, so every visit to a state makes all lower states more attractive. Its histogram probability follows the recursion $P(k\mid q) = \sum_i p(i\mid k - e_i, q)\,P(k - e_i\mid q)$, and simulations of such processes follow the predicted q-exponential (6.26) at every length $N$, with a fixed exponent and a $\beta$ that grows with $N$ as the walk "ages". The workflow is the point: start from the update rule of a path-dependent process, compute its entropy from the deformed multiplicity, and maximize it to predict the (possibly time-dependent) distribution.

## 6.9 Three faces revisited: Pólya urns and shrinking sample spaces

Two processes from Chapters 2 and 3 show explicitly that the three entropies separate. Both are building blocks of real complex dynamics: self-reinforcement and progressive constraint.

### The Pólya urn

An urn holds $a_i$ balls of color $i$, $A = \sum_i a_i$ in total. Each drawn ball is returned together with $\delta$ new balls of its color. After $N$ draws with histogram $k$,

\begin{equation*}
p(i\mid k, \theta) = \frac{q_i + \gamma k_i}{1 + \gamma N}, \qquad q_i = \frac{a_i}{A}, \quad \gamma = \frac{\delta}{A},
\tag{6.27}
\end{equation*}

where $\theta = (q,\gamma)$. For $\gamma = 0$ this is drawing with replacement, a Bernoulli process. An urn observed after $N_1$ draws is a fresh urn with updated priors and a smaller reinforcement $\gamma' = \gamma/(1+\gamma N_1)$; whether it ends in **winner-takes-all** (WTA) dynamics is decided by the luck of the early draws. Consider strong reinforcement and a winning color $j$. The losers share $1 - p_j(N) = (1-q_j)/(1+\gamma N)$, so the information needed per draw vanishes and the total grows only logarithmically. Measuring the effective number of states by $\ln W = S_S$ of the urn's composition gives a power-law phase space, hence a Tsallis class with $c$ that can even turn negative (violating SK3). The maximum entropy functional is unusual: for strong reinforcement the histogram probability loses its dependence on the multinomial coefficient, and with $\phi = 1$:

\begin{equation*}
\begin{aligned}
S_{\text{ER}} &\approx \frac{1-q_j}{\gamma}\,\frac{\ln N}{N}, \qquad
W(N) \sim (1+\gamma N)^{\frac{1-q_j}{\gamma}} \;\Rightarrow\; S_{\text{EXT}} = S_{c,0},\ \ c = 1 - \frac{\gamma}{1-q_j},\\
S_{\text{MEP}} &\approx -\sum_{i=1}^{W}\ln\!\left(p_i + \frac{1}{N}\right) \;\approx\; (W-1)\ln N \quad \text{(WTA)} .
\end{aligned}
\tag{6.28}
\end{equation*}

Three different functionals describe one process. Individual urns are hard to predict, but ensembles of urns have stable rank-ordered frequency distributions, and these the maximum entropy functional predicts well.

### The sample-space-reducing process

An SSR process (Chapters 2 and 3) is a ball bouncing down a staircase of $W$ steps: from step $i$ it lands on any lower step $j < i$, with probability $q_j/Q_{i-1}$ where $Q_i = \sum_{s \le i} q_s$, and from the bottom step it is put back anywhere. Restarting makes it quasi-ergodic, with a stationary distribution but no detailed balance, and the visiting frequencies follow Zipf's law $p_i = p_1/i$ with $1/p_1 \approx \ln W$. Being Markov, its entropy rate is the averaged conditional entropy (6.8). Its effective number of choices per step, $\ln \bar W = \sum_i p_i \ln W(i)$ with $W(1) = W$ and $W(i) = i - 1$, has the same value. Counting sequences row by row (each run ends at state 1, so there are $k_1$ runs and state $i$ is visited in $k_i$ of them) gives $M(k) = \prod_{i\ge2}\binom{k_1}{k_i}$. For uniform priors:

\begin{equation*}
\begin{aligned}
S_{\text{ER}} &= -\sum_i p_i\sum_j p(j\mid i)\ln p(j\mid i) = p_1\ln W + \sum_{i=2}^{W} p_i\ln(i-1) \approx \tfrac12\ln W + O(1),\\
S_{\text{MEP}} &= -\sum_{i=2}^{W}\Big[p_i\ln\frac{p_i}{p_1} + (p_1 - p_i)\ln\!\Big(1 - \frac{p_i}{p_1}\Big)\Big], \qquad
\bar W_{AB} = \bar W_A \bar W_B\, e^{-\kappa} \;\Rightarrow\; S_{\text{EXT}} = -\sum_i p_i\ln p_i .
\end{aligned}
\tag{6.29}
\end{equation*}

For large $W$, $\ln \bar W \approx \tfrac12\ln W + \kappa$ with a constant $\kappa$ of order one, so $\bar W \approx e^{\kappa}\sqrt{W}$. Nesting a copy of process $B$ into each state of $A$ multiplies the effective state counts and divides by $e^{\kappa}$, which still means exponential growth under repeated composition, and the extensive entropy is BGS. The maximum entropy functional is not of trace form, because the restart couples state 1 to every other state; SSR processes break more than one SK axiom. Numerically the information rate, the maximum entropy and the cross-entropy agree (Figure 6.3), at about half the $\ln W$ needed for an i.i.d. source with the same states. Driven, dissipative systems are thus more compressible than equilibrium ones: non-equilibrium stationary states occupy a smaller, more structured part of the space of paths compatible with the same constraints.

```{code-cell} python
:tags: [hide-input]
# Sample-space-reducing process with restarts: information rate and maximum entropy versus number of states.
rng = np.random.default_rng(3)
def ssr(W, N):
    u = rng.random(N); x = np.empty(N, int); lp = np.empty(N); i = W
    for n in range(N):
        m = W if i == 1 else i - 1          # number of reachable states
        i = int(u[n] * m) + 1; x[n] = i; lp[n] = np.log(m)
    return x, lp
Ws = np.array([10, 30, 100, 300, 1000, 3000, 10000]); ser, smep, sbgs = [], [], []
for W in Ws:
    x, lp = ssr(W, 150_000)
    p = np.bincount(x, minlength=W + 1)[1:] / x.size; p1, pi = p[0], p[1:][p[1:] > 0]
    ser.append(lp.mean()); smep.append(-np.sum(pi * np.log(pi / p1) + (p1 - pi) * np.log(1 - pi / p1)))
    sbgs.append(-np.sum(p[p > 0] * np.log(p[p > 0])))
Wf = np.unique(np.logspace(1, 4, 60).astype(int)); th = []
for W in Wf:                                 # Eq. (6.29) with exact Zipf frequencies p_i = p_1 / i
    i = np.arange(1, W + 1); pz = (1 / i) / np.sum(1 / i)
    th.append(pz[0] * np.log(W) + np.sum(pz[1:] * np.log(i[1:] - 1)))
glue("ssr_ser1e4", float(ser[-1]), display=False); glue("ssr_lnW1e4", float(np.log(1e4)), display=False)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(Wf, np.log(Wf), color=ink2, ls=":", label=r"i.i.d. uniform source, $\ln W$")
ax.plot(Ws, sbgs, "^", color=c3, label=r"$-\sum p_i \ln p_i$ of visits")
ax.plot(Wf, th, color=c1, lw=1.6, label=r"$S_{\mathrm{ER}}$, Eq. (6.29), Zipf frequencies")
ax.plot(Ws, ser, "o", color=c1, mfc="none", ms=8, label=r"$S_{\mathrm{ER}}$, simulated")
ax.plot(Ws, smep, "x", color=c2, ms=7, label=r"$S_{\mathrm{MEP}}$, simulated frequencies")
ax.set(xscale="log", xlabel="Number of states $W$", ylabel="Entropy (nats per step)"); ax.legend(fontsize=9)
plt.show()
```

*Figure 6.3. Three entropies of a restarting SSR process with uniform priors, from 150 000 steps for each $W$. The simulated information rate (circles) matches Equation (6.29) evaluated with Zipf frequencies (line), and the maximum entropy functional (crosses) agrees with both. At $W = 10^4$ the process needs {glue:text}`ssr_ser1e4:.2f` nats per step, against {glue:text}`ssr_lnW1e4:.2f` for an i.i.d. source on the same states. The Shannon formula applied to the visit frequencies (triangles) gives yet another number: none of the three faces equals the naive formula.*

## 6.10 Worked example

**Problem.** In a hillslope model divided into $N$ grid cells, suppose only cells along the edge of the saturated area are free to switch, so the number of distinguishable configurations grows as $W(N) = \exp(2\sqrt{N})$ (the edge of a compact patch has about $\sqrt N$ cells). (a) Find the class $(c,d)$. (b) Which entropy is extensive, and what is its value at the uniform distribution? (c) Compare $S/N$ with BGS for $N = 100$ and $N = 10^4$. (d) What distribution does maximum entropy give with this entropy?

**(a) Exponents.** With $\ln W = 2N^{1/2}$, $W'/W = N^{-1/2}$ and $N W'/W = \sqrt N \to \infty$, so by (6.21) $1/(1-c) \to \infty$ and $c = 1$. Then $d = \lim 2\sqrt{N}\cdot\left(1/\sqrt{N} + 0\right) = 2$. The class is $(1,2)$, the general result $d = 1/\gamma$ for $\ln W \propto N^\gamma$.

**(b) Extensive entropy.** It is the Anteneodo–Plastino case of (6.16) with $d = 2$, $S_{1,2}[p] = \tfrac12\big[e\sum_i\Gamma(3, 1-\ln p_i) - 1\big]$. At $p_i = 1/W$, with $L = \ln W$ and $\Gamma(3,x) = (x^2 + 2x + 2)e^{-x}$, the sum becomes $S_{1,2}(W) = \tfrac12\big[(1+L)^2 + 2(1+L) + 2 - 1\big] = \tfrac12 (L + 2)^2$. With $L = 2\sqrt N$ this is $S = 2(\sqrt N + 1)^2 = 2N + 4\sqrt N + 2$, linear in $N$ to leading order: extensive.

**(c) Numbers.** For $N = 100$: $L = 20$, $S_{1,2} = 242$, $S/N = 2.42$, whereas BGS gives $\ln W/N = 0.20$. For $N = 10^4$: $L = 200$, $S_{1,2} = 20\,402$, $S/N = 2.04$, while BGS gives $0.02$. The $(1,2)$-entropy per cell converges to 2; BGS per cell decays as $2/\sqrt N$.

**(d) Distribution.** By (6.19) with $c = 1$, $d = 2$ and $r = 1/(1-c+cd) = 1/2$, $p(x) \propto \exp\{-[(1+2x)^{1/2} - 1]\}$: a stretched exponential with exponent 1/2. The code below checks the scaling laws (6.13) numerically from the general formula.

```{code-cell} python
:tags: [hide-input]
# Worked example: scaling exponents of the (1,2)-entropy and extensivity for W(N) = exp(2 sqrt N).
xg, wg = np.polynomial.laguerre.laggauss(60)
S12 = lambda L: (np.sum(wg * (1 + L + xg) ** 2) - 1) / 2       # S_{1,2} at the uniform distribution, L = ln W
L = 1e5                                                         # ln W for a very large W
r_lam = S12(L + np.log(10)) / S12(L)                            # lambda = 10 -> lambda^(1-c)
r_a = S12(2 * L) / S12(L)                                       # a = 1, c = 1 -> (1+a)^d
print(f"S(10W)/S(W) = {r_lam:.4f}  (1 for c = 1);  S(W^2)/S(W) = {r_a:.4f}  (2^d = 4 for d = 2)")
for N in (100, 10_000):
    Lw = 2 * np.sqrt(N)
    print(f"N = {N:6d}:  S_12/N = {S12(Lw) / N:.3f},  BGS ln W/N = {Lw / N:.3f}")
glue("we_ra", float(r_a), display=False); glue("we_s100", float(S12(20.0)), display=False)
```

The numerical ratios, {glue:text}`we_ra:.4f` for $a = 1$, confirm $d = 2$, and $S_{1,2}$ at $N = 100$ is {glue:text}`we_s100:.1f`, as found by hand. Whether real hillslopes behave this way is not the point; the example shows how a geometric constraint on the active elements fixes the entropy before any data are fitted.

## 6.11 Key equations

- (6.1)–(6.2) Trace-form and BGS entropy; Boltzmann entropy and its link to thermodynamic entropy.
- (6.3)–(6.5) Extensivity versus additivity; temperature and first law; Boltzmann distribution, partition function and free energy.
- (6.6)–(6.8) Von Neumann and Rényi entropies; Shannon entropy and conditional entropy; entropy rate of an ergodic Markov source.
- (6.9)–(6.12) Multinomial factorization, entropy versus cross-entropy and relative entropy, maximum entropy solution, and the degeneracy of the three entropies.
- (6.13) Scaling laws defining the exponents $c$ and $d$.
- (6.14)–(6.16) The $(c,d)$-entropy and its BGS, Tsallis and Anteneodo–Plastino special cases.
- (6.17)–(6.19) Generalized logarithm, Lambert-W exponential and its limiting distributions.
- (6.20)–(6.21) Extensivity condition; $(c,d)$ from phase-space growth $W(N)$.
- (6.22) Nonlinear Fokker–Planck equation of anomalous diffusion.
- (6.23)–(6.26) Generalized factorization, deformed multinomial, resulting entropy and its q-exponential maximizer.
- (6.27)–(6.28) Pólya urn update and its three entropies under winner-takes-all dynamics.
- (6.29) SSR process: information rate, maximum entropy functional and extensive entropy.

## 6.12 Check your understanding

1. A dry–wet day chain has $p(\text{wet}\mid\text{dry}) = 0.1$ and $p(\text{wet}\mid\text{wet}) = 0.5$. Find the stationary wet-day frequency, the entropy of the marginal frequencies and the entropy rate (bits per day). How many bits does a year of record need at least?
2. A system's phase space grows as $W(N) = N^3$. Find $(c,d)$, name the entropy, and give the tail exponent of the distribution that maximizes it.
3. Why do the notions of additive and extensive entropy coincide for an ideal gas but not for the constrained coin sequence of Section 6.7?
4. A Pólya urn has a winning color with $q_j = 0.2$ and reinforcement $\gamma = 0.4$. Find $c$ for its extensive entropy, and the total information (nats) needed to encode the first $N = 10^4$ draws. Compare with drawing with replacement from 5 equally likely colors.
5. Rényi entropy is not of trace form. Why does it nevertheless fall into the same class as BGS entropy, and why does that make it unsuitable for systems that break SK4?

```{admonition} Answers
:class: dropdown
1. $q_{\text{wet}} = 0.1/(0.1 + 0.5) = 1/6$. Marginal entropy $H_2(1/6) = 0.650$ bits. Entropy rate $h = \tfrac56 H_2(0.1) + \tfrac16 H_2(0.5) = \tfrac56(0.469) + \tfrac16(1) = 0.558$ bits per day, by (6.8). A year needs at least about $365 \times 0.558 \approx 204$ bits, against $237$ bits if days were independent with the same frequencies.
2. $N W'/W = 3$, so $1/(1-c) = 3$, $c = 2/3$, and $d = 0$: Tsallis entropy with $q = 2/3$. Its maximizer is a q-exponential (6.19) with tail $p \propto x^{-1/(1-c)} = x^{-3}$.
3. For independent molecules the joint states are all pairs, $W_{AB} = W_A W_B$, so the additive logarithm is also extensive. In the constrained sequence, $W(N) = N + 1$: joining two sequences of length $N$ gives $2N + 1$ states, far fewer than $(N+1)^2$, so $\ln W$ is additive but not extensive, and a power-law class (here $c = 0$, at the edge of SK3) is needed.
4. $c = 1 - \gamma/(1-q_j) = 1 - 0.4/0.8 = 0.5$, and $W(N) \sim (1 + 0.4N)^2$. The information is $N S_{\text{ER}} \approx \frac{1-q_j}{\gamma}\ln N = 2\ln 10^4 \approx 18.4$ nats, against $N\ln 5 \approx 16\,094$ nats for independent draws: almost nothing remains to be learned once the winner is established.
5. For independent subsystems $S_\alpha(AB) = S_\alpha(A) + S_\alpha(B)$, and its maximum $\ln W$ scales exactly like BGS, giving $(c,d) = (1,1)$. Its scaling therefore presumes the exponential phase-space growth of independent elements, which is what fails in systems that break SK4.
```

## 6.13 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 6.
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27, 379–423 and 623–656.
- Jaynes, E. T. (1957). Information theory and statistical mechanics. *Physical Review*, 106(4), 620–630.
- Tsallis, C. (1988). Possible generalization of Boltzmann–Gibbs statistics. *Journal of Statistical Physics*, 52, 479–487.
- Hanel, R., and Thurner, S. (2011). A comprehensive classification of complex statistical systems and an axiomatic derivation of their entropy and distribution functions. *Europhysics Letters*, 93, 20006.
- Cover, T. M., and Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.). Wiley.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
