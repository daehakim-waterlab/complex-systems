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

# 1. What Makes a System Complex

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 1.
```

```{admonition} Core ideas
:class: tip
1. Complexity science borrows from three traditions: quantitative prediction from physics, evolution and networks from biology, and multilayer social ties and strategic interaction from the social sciences.
2. Physics succeeds because its interactions are few in kind, uniform, dominated by one force and fixed in time, so a system can be isolated and solved. Complex systems break each condition.
3. Interactions in complex systems are specific (who acts on whom matters), of several types at once, and they change as the system runs. They are recorded as time-dependent multilayer networks $M^{\alpha}_{ij}(t)$.
4. Evolutionary systems keep rewriting their own boundary conditions and their space of possible states, so they are better described by update rules (algorithms) than by closed-form equations.
5. Robust yet adaptive behavior is linked to operating near the boundary between order and chaos, where the largest Lyapunov exponent is close to zero; self-organized criticality is one way a system can get there on its own.
6. Working definition: element states and the networks linking them co-evolve. Computers make such systems tractable by simulating many artificial histories.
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

## 1.1 A field with three parents

Complexity science does not belong to any single parent discipline; it takes one ingredient each from physics, biology and social science and combines them into something none offers alone. The quickest way to see what is new is to ask what each parent does well and where its methods stop working. The chapter follows that route and ends with a working definition that organizes the book.

## 1.2 The physics inheritance

### Why physics can be solved by hand

Physics is the quantitative, experimental and predictive study of matter and its interactions; its claims are numbers, and any laboratory repeating a well-posed experiment gets the same answer. Behind this success lie a few lucky properties of the four fundamental forces (gravity, electromagnetism, the weak and the strong nuclear force). They act the same everywhere (**homogeneity**) and in every direction (**isotropy**), so forces derive from potentials, two-body problems reduce to one-body problems, and a particle in a crowd can be treated as responding to one averaged field (the **mean-field** approximation). Their strengths differ by many orders of magnitude (gravity is roughly $10^{-41}$ of the strong force), so one force dominates any given phenomenon. And they are not selective: identical particles interact identically, with a strength set by force type and distance. In complex systems several interaction types of comparable strength act at once, and only selected pairs or subsets of elements are coupled, which is why networks are needed to record who is linked to whom.

### Prediction, boundary conditions and Laplace's demon

Since Newton, understanding has meant writing a differential equation, solving it and comparing the solution with measurements. For one body and for a system with state vector $\mathbf{X}$,

\begin{equation*}
m\,\frac{d^2x}{dt^2} = F(x), \qquad \frac{d^2\mathbf{X}}{dt^2} = \mathbf{G}(\mathbf{X}(t))
\tag{1.1}
\end{equation*}

where $x$ is position (m), $t$ time (s), $m$ mass (kg), $F$ force (N) and $\mathbf{G}$ a high-dimensional function of all forces per unit mass. A prediction needs initial or boundary conditions, and fixing them cuts the system out of the rest of the universe; that this cut is possible is a large part of why physics advanced before computers. Laplace imagined a being that knows all equations and initial conditions and can therefore compute the future. Poincaré showed that already three gravitating bodies have no general closed-form solution, which opened the way to chaos theory; for $10^{23}$ molecules the program is hopeless.

### Statistical mechanics and the changing meaning of prediction

Gases remain predictable, but in a weaker sense. Nobody can say which molecule leaves a boiling pot first, yet water reliably freezes at 0°C and boils at 100°C at sea-level pressure. What can be predicted is a distribution, such as the Maxwell–Boltzmann speed distribution

\begin{equation*}
p(v) \propto v^2 \exp\!\left(-\frac{m v^2}{2 k_B T}\right)
\tag{1.2}
\end{equation*}

where $v$ is molecular speed (m s⁻¹), $m$ molecular mass (kg), $T$ temperature (K) and $k_B = 1.38\times10^{-23}$ J K⁻¹. Statistical mechanics links a **macrostate** (temperature, pressure) to the many **microstates** (all positions and velocities) compatible with it, through the Boltzmann–Gibbs entropy. It works superbly for many weakly interacting particles, and physical matter has only a handful of phases. Most real systems, however, consist of many strongly and non-linearly interacting parts whose interactions change in time.

Prediction has thus changed meaning: exact trajectories in classical mechanics, probabilistic statements about collectives with Boltzmann, ensemble-only determinism in quantum mechanics, and practical unpredictability of chaotic but deterministic systems. Complex systems add uncertainty about the interactions themselves, so probabilistic forecasts require detailed knowledge of who interacts with whom, hence data and heavy computation.

### Equations versus algorithms

Physics is mostly **analytic**: interactions are given and fixed, and the task is to solve for the motion. In a complex system the interactions are outputs of the dynamics, like a machine whose wiring changes while it runs. A steam engine is best described as a sequence of rules (pressure rises, a valve opens, a piston moves, another valve closes) rather than by equations of motion for every part. Complex systems are therefore described **algorithmically**, by rules that update states and interactions at each step. Testable quantitative predictions are possible in both paradigms, and analytic treatment works whenever changes of the interactions can be neglected.

### A physicist's view of complexity

Seen from physics, complex systems have many elements with states (age, wealth, opinion, soil moisture), possibly random. These are **generalized matter**, anything with states that interacts, linked by **generalized interactions** such as exchanges of messages, goods, water or information, several of similar strength at once. Dynamics is usually non-linear, often driven and chaotic, and can produce many coexisting phases and collective behavior not visible in the parts, called **emergence** (physics knows mild forms, such as the liquid phase of water). Complexity theory can then be defined as a quantitative, testable and predictive science of generalized matter linked by generalized interactions, written as

\begin{equation*}
M^{\alpha}_{ij}(t)
\tag{1.3}
\end{equation*}

how strongly element $j$ acts on element $i$ through interaction type $\alpha$ at time $t$, with zero meaning no interaction of that type. A system with many macrostates raises new questions: how many are there, how often do they co-occur, in what order do they appear, how long do they last, and how likely are transitions between them? General answers are still missing.

### Why equilibrium chemistry is not enough

Chemical bonds are specific, yet chemistry is not usually counted as a theory of complex systems, because most of it rests on equilibrium. For a reaction $aA + bB \rightleftharpoons sS + tT$ with forward and backward rate constants $k_+$ and $k_-$, the law of mass action gives

\begin{equation*}
K = \frac{k_+}{k_-} = \frac{\{S\}^s\{T\}^t}{\{A\}^a\{B\}^b}
\tag{1.4}
\end{equation*}

where braces denote activities (effective concentrations) and $a, b, s, t$ are stoichiometric coefficients. Equation (1.4) is a fixed-point condition for stationary concentrations. Many complex systems are instead driven away from equilibrium, where no fixed-point equation applies; self-organized criticality (Section 1.3) is one handle on such systems and on the power laws they produce. Specificity alone does not make a system complex, although autocatalytic reaction cycles are prototypes of complex systems.

## 1.3 The biology inheritance

### Living matter and small-number chemistry

A minimal characterization of living matter, due to Kauffman, has three parts: it replicates itself, it runs through at least one thermodynamic work cycle (converting energy gradients into work and returning to its starting state), and it is localized, typically in cells. Life is therefore permanently out of equilibrium. Inside a cell, genes are switched on and off by protein complexes binding to DNA, in reactions that involve only a few molecules. Molecules then cannot be assumed to meet at random, equilibrium loses its meaning, and the law of mass action fails. Active transport makes molecular motion anomalous; one non-linear form used for it is

\begin{equation*}
\frac{\partial p(x,t)}{\partial t} = D\,\frac{\partial^{2+\nu}}{\partial x^{2+\nu}}\big[p(x,t)\big]^{\mu}
\tag{1.5}
\end{equation*}

where $p$ is the probability density of a molecule's position $x$ at time $t$, $D$ a diffusion coefficient, and $\mu$ and $\nu$ exponents (ordinary diffusion has $\mu = 1$, $\nu = 0$). Binding also depends on molecular state (phosphorylated or not), and with few molecules reaction rates fluctuate so strongly that fluctuation theorems become relevant.

Much of molecular biology is discrete: a gene is on or off, two proteins bind or do not, and discrete interactions are naturally networks. Three are standard: **metabolic networks** (substances linked by reactions or catalysis), **protein–protein interaction networks** (stable or transient binding), and **gene-regulatory networks**, often modeled as Boolean networks in which each gene's state is a logical function of its regulators.

### Evolution and why it escapes physics

Evolution creates and destroys diversity, in biology and equally in technology and economies, where innovation recombines existing goods into new ones, most of which fail. Its Darwinian core is replication with random variation followed by selection, with fitness showing up as reproductive success. The narrative convinces but hardly predicts, since future fitness depends on future environments, and it does not explain bursts of diversification or mass extinction; the statistics of evolution may be within reach. Genetic algorithms use the same scheme for optimization.

Abstractly, evolution is a three-step loop: something new appears, it interacts with its environment and survives or vanishes, and if it survives it becomes part of the environment that later newcomers face. In the language of physics, the environment acts as the boundary conditions, and here they change with every step of the dynamics. Equations coupled to their own boundary conditions cannot in general be solved, unless the environment changes much more slowly than the elements. Moreover the **phase space** cannot be listed in advance, since new kinds of elements keep appearing; collecting statistics resembles throwing a die whose number of faces changes between throws.

Kauffman's **adjacent possible** narrows the problem: it is the set of states reachable from the present one in a single step. For a falling stone it is one next point on a parabola; for an ecosystem or an economy it is enormous, and each realized step reshapes the next adjacent possible. Evolution can be pictured as a process that keeps filling its adjacent possible, which makes the dynamics path-dependent (Chapters 5 and 6). Reductionism fails here, because the parts and their context co-evolve.

### Robust and adaptive: the edge of chaos

Living systems are robust (they resist perturbations) and adaptive (they change when the environment demands it). One proposed reconciliation uses the largest **Lyapunov exponent** $\lambda$, the rate at which two neighboring trajectories drift apart:

\begin{equation*}
|\delta \mathbf{X}(t)| \approx e^{\lambda t}\,|\delta \mathbf{X}(0)|
\tag{1.6}
\end{equation*}

where $|\delta \mathbf{X}(0)|$ and $|\delta \mathbf{X}(t)|$ are the separations initially and at time $t$. For $\lambda > 0$ the dynamics is chaotic; for $\lambda < 0$ trajectories converge to an attractor (a fixed point, a limit cycle or a fractal set); $\lambda = 0$ is the **edge of chaos**. A system just on the regular side is stable, yet a small parameter change pushes it into the chaotic regime, where it explores phase space quickly and can find a new regular state suited to the changed environment, much like simulated annealing. The standard example is the logistic map,

\begin{equation*}
x_{t+1} = r\,x_t(1 - x_t), \qquad \lambda = \lim_{T\to\infty}\frac{1}{T}\sum_{t=0}^{T-1}\ln\left|r\,(1 - 2x_t)\right|
\tag{1.7}
\end{equation*}

where $x_t \in [0,1]$ is a dimensionless state (a population relative to its carrying capacity) and $r \in [0,4]$ a growth parameter; the sum averages the log of the local stretching $|dx_{t+1}/dx_t|$ along the orbit.

```{code-cell} python
:tags: [hide-input]
# Largest Lyapunov exponent of the logistic map, Equation (1.7), on a fine grid of r.
r = np.linspace(2.5, 4.0, 3000)
x = np.full_like(r, 0.3)
lam = np.zeros_like(r)
for t in range(2500):                     # first 500 iterations discarded as transients
    x = r * x * (1 - x)
    if t >= 500:
        lam += np.log(np.abs(r * (1 - 2 * x)) + 1e-300) / 2000
glue("le_frac_chaos", float(100 * (lam > 0.005).mean()), display=False)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(r, lam, color=c1, lw=0.7)
ax.axhline(0, color=ink2, lw=1)
ax.set_ylim(-2, 1)
ax.set_xlabel("Growth parameter $r$"); ax.set_ylabel(r"Lyapunov exponent $\lambda$")
ax.text(2.55, 0.6, r"$\lambda>0$: chaotic", color=c2)
ax.text(2.55, -1.6, r"$\lambda<0$: periodic or fixed point", color=c3)
plt.show()
```

*Figure 1.1. Largest Lyapunov exponent of the logistic map from Equation (1.7). Above $r \approx 3.57$ chaotic and periodic windows alternate on ever finer scales, and the exponent touches zero only at isolated values of $r$. On this grid about {glue:text}`le_frac_chaos:.0f`% of the $r$ values between 2.5 and 4 are chaotic.*

### Finding the edge without fine tuning

The set where $\lambda = 0$ is tiny (often of measure zero), so how could evolution find it? One answer is that in some evolutionary models the region of near-zero exponents is inflated into a broad band (Chapter 5). Another is **self-organized criticality** (SOC): a slowly driven system organizes itself into a critical state without anyone tuning a parameter. Ordinary criticality needs tuning; near the Curie temperature $T_c$ of a magnet the susceptibility diverges as

\begin{equation*}
\chi \propto |T - T_c|^{-\gamma}
\tag{1.8}
\end{equation*}

where $\chi$ is the magnetic susceptibility, $T$ the temperature (K) and $\gamma$ a critical exponent, and correlations span the whole sample only at $T = T_c$. A self-organized critical system has the critical point as its attractor. The standard picture is a pile of sand fed grain by grain: avalanches flatten slopes that are too steep, deposition steepens gentle ones, and the pile hovers around a critical slope. In the Bak–Tang–Wiesenfeld lattice version each site $i$ holds $z_i$ grains, and a site with $z_i \ge 4$ topples,

\begin{equation*}
z_i \to z_i - 4, \qquad z_j \to z_j + 1 \quad \text{for the four neighbors } j \text{ of } i
\tag{1.9}
\end{equation*}

with grains falling off the edges. Avalanche sizes in the stationary state follow an approximate power law, the fingerprint of **scale invariance**. SOC has been proposed for rainfall, earthquakes, forest fires, heartbeats and markets; criticality, multiplicative processes, preferential growth and sample-space reduction are other routes to power laws (Chapter 3).

```{code-cell} python
:tags: [hide-input]
# Bak-Tang-Wiesenfeld sandpile on a 30 x 30 grid with open boundaries, Equation (1.9).
rng = np.random.default_rng(7)
L, z, sizes = 30, np.zeros((30, 30), dtype=int), []
for n, (i, j) in enumerate(rng.integers(0, L, (25000, 2))):
    z[i, j] += 1
    s, stack = 0, [(i, j)]
    while stack:
        a, b = stack.pop()
        if z[a, b] < 4:
            continue
        z[a, b] -= 4; s += 1; stack.append((a, b))
        for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= c < L and 0 <= d < L:
                z[c, d] += 1; stack.append((c, d))
    if n >= 5000 and s > 0:               # first 5000 grains build up the pile
        sizes.append(s)
sizes = np.array(sizes)
e = np.logspace(0, np.log10(sizes.max() + 1), 25); mid = np.sqrt(e[:-1] * e[1:])
h = np.histogram(sizes, bins=e, density=True)[0]
m = (h > 0) & (e[:-1] >= 2) & (e[1:] <= 200)
fit = np.polyfit(np.log10(mid[m]), np.log10(h[m]), 1)
glue("sp_slope", float(-fit[0]), display=False)
glue("sp_max", int(sizes.max()), display=False)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.loglog(mid[h > 0], h[h > 0], "o", color=c1, ms=5)
ax.loglog([2, 200], 10 ** np.polyval(fit, np.log10([2, 200])), color=c2, label=f"fitted slope −{-fit[0]:.2f}")
ax.set_xlabel("Avalanche size $s$ (number of topplings)"); ax.set_ylabel("Probability density")
ax.legend()
plt.show()
```

*Figure 1.2. Avalanche sizes in a simulated sandpile after a warm-up period. Over two decades the density falls roughly as $s^{-\tau}$ with $\tau \approx$ {glue:text}`sp_slope:.2f`; the largest avalanche had {glue:text}`sp_max:d` topplings, and the bend at large $s$ comes from the finite grid. Studies on much larger grids find $\tau$ near 1.2–1.3 (Chapter 3); small grids give flatter fits. No parameter was tuned to obtain the power law.*

In sum, biology contributes these ingredients: interactions are specific, discrete and networked; systems are out of equilibrium (though SOC makes some of their statistics understandable); many evolve and thereby change their own context; many are robust and adaptive at once, possibly near the edge of chaos; and most carry memory and are path-dependent, hence generally neither Markovian nor ergodic.

## 1.4 The social-science inheritance

Social science studies interactions among people and their consequences for society. It has been largely qualitative because long, multidimensional, time-resolved data were scarce and because many social events happen once and cannot be repeated; digital traces of everyday life are removing the first obstacle. Social processes share biology's difficulties (evolution, path dependence, disequilibrium, context dependence) and play out on several levels at once, which linear regression, basic statistics and game theory handle poorly; some economic theories have even survived contrary evidence. Two contributions are nevertheless central to complexity science.

- **Multilayer networks.** People are tied by many kinds of relation at once (kinship, friendship, trade, trust, communication, hostility), of comparable strength; each kind forms a layer over the same set of people.
- **Game theory.** It predicts the outcome of interactions among rational agents who maximize a payoff, each knowing the others do the same. Before computers it was one of the few mathematical handles on interacting agents. Repeated games were long thought to explain cooperation, a view challenged by zero-determinant strategies in the iterated prisoner's dilemma.

Social systems are thus time-varying multiplex networks. Nodes (people, firms, water-user associations) carry states such as wealth or opinion; links of different types form, are rewired and disappear. States influence linking (lenders choose solvent partners) and links influence states (opinions spread along ties), the textbook case of co-evolution.

## 1.5 A working definition: states and networks that co-evolve

The book condenses all this into one claim: a complex system is a multilayer network whose links and node states co-evolve. Many elements $i, j$ interact through one or several kinds of interaction $\alpha$, each a layer of a multilayer network, with time-dependent strengths $M^{\alpha}_{ij}(t)$, Equation (1.3); interactions are usually exchanges of something (bosons, electrons, money, water, information). Elements carry states $\sigma_i(t)$, scalars or vectors, changed by internal dynamics or external driving. States and interactions influence each other, the dynamics is strongly non-linear, and the other layers supply the context for any one layer. The description is algorithmic, because discrete changes of links and states feed back on each other; the dynamics is path-dependent and often non-ergodic; and memory can sit in the nodes or in slowly changing networks that record the recent past. Formally, with $\Delta$ meaning "change over the next time step" rather than a true derivative,

\begin{equation*}
\begin{aligned}
\Delta\,\sigma_i(t) &\sim F\big(M^{\alpha}_{ij}(t),\, \sigma_j(t)\big),\\
\Delta\,M^{\alpha}_{ij}(t) &\sim G\big(M^{\beta}_{ij}(t),\, \sigma_j(t)\big)
\end{aligned}
\tag{1.10}
\end{equation*}

where $F$ and $G$ are deterministic or stochastic update rules that include the sums over $j$ and over layers. The first line alone is the physics template: given $F$, fixed interactions (in physics one static force depending on distance) and initial states, one solves for trajectories. Systems governed by the first line alone are not regarded as complex, no matter how intricate they are. The second line lets interactions evolve with the states and the networks, and the pair is generally not solvable analytically, except when states and networks change on very different time scales. Equation (1.10) is empty until $F$ and $G$ are specified, and much of complexity science consists of finding them, as formulas or update rules, for concrete systems. Natural extensions add cross-layer couplings $M^{\alpha\beta}_{ij}$, embed elements in space and time, and give elements and links explicit memory.

A water example: farms along a river are linked by water-sharing agreements (one layer) and by information exchange (another). A farm's storage and income depend on who shares with it, and agreements are made, renewed or dropped depending on the partners' storage and reliability: state and network co-evolve. The owner's birth year is also a state, but it neither shapes nor responds to the networks, so that pairing is not complex. Data sets that log every state change and every interaction (phone networks, cell-wide gene activity, transaction records, dense hydrological sensor networks) now let us watch Equation (1.10) at work even where it cannot be solved, and agent-based models can often be written exactly in this form.

```{code-cell} python
:tags: [hide-input]
# Adaptive voter model, a minimal case of Equation (1.10): pick a link; if its ends disagree,
# with probability p the node rewires to a random node (G), otherwise it copies the opinion (F).
def adaptive_voter(p, N=1000, k=4, sweeps=300, seed=3):
    rng = np.random.default_rng(seed)
    E = rng.integers(0, N, (N * k // 2, 2)); E = E[E[:, 0] != E[:, 1]]
    s, rho = rng.integers(0, 2, N), []
    for t in range(sweeps * N):
        e = rng.integers(len(E))
        i, j = E[e] if rng.random() < 0.5 else E[e][::-1]
        if s[i] != s[j]:
            if rng.random() < p:
                n = rng.integers(N)
                if n != i:
                    E[e] = (i, n)
            else:
                s[i] = s[j]
        if t % (N // 2) == 0:
            rho.append((s[E[:, 0]] != s[E[:, 1]]).mean())
    return np.arange(len(rho)) / 2, np.array(rho), min(s.mean(), 1 - s.mean())

fig, ax = plt.subplots(figsize=(6.4, 3.9))
for p, col in ((0.3, c1), (0.6, c3), (0.9, c2)):
    tt, rho, minority = adaptive_voter(p)
    glue(f"av_min_{int(10 * p)}", float(100 * minority), display=False)
    ax.plot(tt, rho, color=col, label=f"rewiring probability p = {p}")
ax.set_xlabel("Time (updates per node)"); ax.set_ylabel("Fraction of disagreeing links")
ax.legend()
plt.show()
```

*Figure 1.3. An adaptive voter model in which opinions spread along links while links joining disagreeing nodes are rewired. With little rewiring ($p = 0.3$, $0.6$) disagreement persists for a long time while opinions slowly drift; with frequent rewiring ($p = 0.9$) disagreeing links vanish almost at once and the network splits into like-minded groups, freezing both opinions in place (the smaller camp keeps {glue:text}`av_min_9:.0f`% of nodes). The macroscopic outcome depends on how the two update rules are coupled.*

## 1.6 Computers and the plan of the book

Until about the 1980s, analytical tools covered differential equations, equilibrium, linearizable systems and weakly interacting random systems; evolution, non-ergodicity, self-organization and path dependence were out of reach mainly for lack of computing power. Agent-based simulations, in which update rules map directly onto code, are now often the only way in. Simulation also answers the repeatability problem of societies, economies and evolution, which have only one history: a model can generate many statistically equivalent artificial histories, from which robustness, resilience, efficiency or the probability of collapse can be estimated. With today's computing and data, the bottleneck is theory, a consistent framework that turns data into understanding.

The book's chapters follow from Equation (1.10). Chapter 2 supplies probability and random processes, Chapter 3 scaling and the mechanisms behind power laws, Chapter 4 networks and dynamics on and of them, and Chapter 5 evolution as an algorithmic process tied to co-evolving networks, with phase diagrams and links to self-organized criticality. Chapter 6 asks how far statistical mechanics, information theory and inference generalize to path-dependent, non-ergodic, non-Markovian systems. The field has already reshaped network science, gene regulation, self-organized criticality, econophysics, epidemiology, systemic risk, allometric scaling and the science of cities. The book aims to add a clearer account of power laws in driven systems, a classification of probabilistic complex systems by their statistics, a generalized entropy, and one algorithmic framework for evolution and co-evolution.

## 1.7 Worked example

**Problem.** For the logistic map, Equation (1.7), (a) find the non-trivial fixed point and its Lyapunov exponent for $r = 2.8$; (b) show that $\lambda = \ln 2$ for $r = 4$; (c) check both numerically; (d) how far apart are two initial conditions $10^{-10}$ apart after 20 steps at $r = 4$?

**Solution.** (a) A fixed point satisfies $x^* = r x^*(1-x^*)$, so $x^* = 1 - 1/r = 0.643$. The stretching factor $|r(1-2x^*)| = |2 - r| = 0.8$ is constant on the stationary orbit, so $\lambda = \ln 0.8 = -0.223$: perturbations shrink by 20% per step. (b) At $r = 4$ the substitution $x = \sin^2(\pi\theta/2)$ turns the map into the doubling map $\theta \to 2\theta \pmod 1$, which stretches every interval by 2, so $\lambda = \ln 2 \approx 0.693$. (d) By Equation (1.6) the separation grows to about $10^{-10}\times 2^{20} \approx 1.0\times10^{-4}$.

```{code-cell} python
def lyap(r, x=0.2, n=10000, burn=1000):
    s = 0.0
    for t in range(burn + n):
        x = r * x * (1 - x)
        s += np.log(abs(r * (1 - 2 * x))) if t >= burn else 0.0
    return s / n
lam28, lam40 = lyap(2.8), lyap(4.0)
glue("we_lam28", float(lam28), display=False)
glue("we_lam40", float(lam40), display=False)
glue("we_tlost", float(np.log(1e10) / np.log(2)), display=False)
print(f"lambda(2.8) = {lam28:.4f} (exact {np.log(0.8):.4f}); lambda(4.0) = {lam40:.4f} (exact {np.log(2):.4f})")
```

(c) The numerical exponents are {glue:text}`we_lam28:.3f` for $r = 2.8$ and {glue:text}`we_lam40:.3f` for $r = 4$, matching the exact values. An error of $10^{-10}$ reaches order one after $\ln(10^{10})/\ln 2 \approx$ {glue:text}`we_tlost:.0f` steps: measuring the initial state a thousand times more precisely buys only about ten more steps of forecast.

## 1.8 Key equations

- (1.1) Newton's equation for one body and for a many-body state vector.
- (1.2) Maxwell–Boltzmann speed distribution: predicting aggregates instead of trajectories.
- (1.3) Time-dependent multilayer interaction strengths $M^{\alpha}_{ij}(t)$.
- (1.4) Law of mass action: equilibrium constant as a fixed-point condition.
- (1.5) Non-linear anomalous diffusion of molecules in cells.
- (1.6) Exponential separation of nearby trajectories; Lyapunov exponent.
- (1.7) Logistic map and its Lyapunov exponent as an orbit average.
- (1.8) Power-law divergence of the susceptibility near a critical point.
- (1.9) Toppling rule of the Bak–Tang–Wiesenfeld sandpile.
- (1.10) Co-evolution of node states and multilayer networks.

## 1.9 Check your understanding

1. List three properties of the fundamental forces that make physical systems solvable by hand, and for each say why it fails for a regional water-allocation system.
2. Why does an evolutionary process defeat the strategy of fixing boundary conditions, and when can it still be treated analytically?
3. Explain the adjacent possible for a falling stone and for a basin's set of water technologies. Why does it introduce path dependence?
4. At $r = 3.2$ the logistic map settles on a two-cycle $x_{a,b} = \big[(r+1) \pm \sqrt{(r+1)(r-3)}\big]/(2r)$. Compute $\lambda$ from Equation (1.7). Is the cycle robust?
5. In Equation (1.10), what changes if $G \equiv 0$? Give a hydrological model of each kind.

```{code-cell} python
:tags: [remove-cell]
r_ = 3.2
xa, xb = (r_ + 1 + np.sqrt((r_ + 1) * (r_ - 3))) / (2 * r_), (r_ + 1 - np.sqrt((r_ + 1) * (r_ - 3))) / (2 * r_)
glue("q4_xa", float(xa), display=False)
glue("q4_xb", float(xb), display=False)
glue("q4_lam", float(0.5 * np.log(abs(r_ * (1 - 2 * xa) * r_ * (1 - 2 * xb)))), display=False)
```

```{admonition} Answers
:class: dropdown
1. Homogeneity and isotropy, dominance of a single force, and non-specific fixed interactions. In water allocation the rules differ by place (upstream versus downstream rights), legal, hydraulic, economic and social interactions act with comparable weight, and who is connected to whom is specific and changes as agreements are renegotiated.
2. Each surviving novelty becomes part of the environment, so the boundary conditions change with the solution. Analytic treatment is possible when the environment changes much more slowly than the elements and can be held fixed on the fast time scale.
3. For the stone it is one point, the next position on its trajectory. For water technologies it is every device or practice that can be built from those already present (drip irrigation needs plastics and pumps). The options realized change what becomes reachable next, so the history of choices shapes the future.
4. $x_a =$ {glue:text}`q4_xa:.4f`, $x_b =$ {glue:text}`q4_xb:.4f`, and since the orbit alternates between them, $\lambda = \tfrac12\ln|r(1-2x_a)\,r(1-2x_b)| =$ {glue:text}`q4_lam:.3f`. It is negative, so perturbations decay and the cycle is robust.
5. With $G \equiv 0$ the networks are fixed and only states change, the physics template: a rainfall–runoff model routing water through a fixed river network. A socio-hydrological model in which levees are raised or abandoned depending on flood damage, and in turn alter flooding, has $G \neq 0$.
```

## 1.10 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 1.
- Bak, P., Tang, C., and Wiesenfeld, K. (1987). Self-organized criticality: An explanation of the 1/f noise. *Physical Review Letters*, 59(4), 381–384.
- Kauffman, S. A. (1993). *The Origins of Order: Self-Organization and Selection in Evolution*. Oxford University Press.
- May, R. M. (1976). Simple mathematical models with very complicated dynamics. *Nature*, 261, 459–467.
- Holme, P., and Newman, M. E. J. (2006). Nonequilibrium phase transition in the coevolution of networks and opinions. *Physical Review E*, 74, 056108.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
