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

# 5. Evolution, Innovation and Combinatorial Change

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 5.
```

```{admonition} Core ideas
:class: tip
1. Evolution is an open-ended, driven process in which entities (species, molecules, technologies, words) appear and vanish. Its diversity changes in bursts separated by quiet spells, and the statistics of these changes are fat-tailed.
2. Replicator equations cover replication, competition, mutation and catalysis for a fixed, known set of species. They cannot handle species that have not yet appeared, so a general evolution algorithm lets states and interaction rules update each other.
3. Fitness defined as growth rate is circular. Landscape models (NK, NKCS, Bak–Sneppen) give fitness an explicit structure; ruggedness controls how far adaptation runs, and the Bak–Sneppen model organizes itself into a critical state with punctuated equilibria.
4. Linear catalytic networks show how fitness emerges from network topology: in the Jain–Krishna model an autocatalytic set appears when the Perron–Frobenius eigenvalue jumps from 0 to at least 1, takes over the system and later collapses when a keystone species is lost.
5. When new entities arise from pairs of existing ones, diversity shows a creative phase transition: below a critical rule density or initial diversity little happens, above it diversity explodes. Adding destructive rules (the CCC model) gives self-organized critical, Schumpeterian dynamics.
6. Export data turn these ideas into measurements: country fitness and product complexity follow from iterations on the country–product network, and a calibrated combinatorial model explains why some economies diversify while others stay trapped.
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

## 5.1 Evolution as an open-ended algorithm

Physics also studies change over time, but evolution in the sense of this chapter is narrower: a process that alters the *composition* of a large set of interacting entities by creating some and eliminating others. The entities may be biological species, molecules, technologies, firms, products or words, and the central observable is **diversity**, the number of entities present. Evolutionary systems collect most themes of this book: they are algorithmic, states and interactions co-evolve (Chapter 4), they are driven and dissipative (Chapter 2), they produce power laws (Chapter 3), and they often appear self-organized critical (Chapter 1).

Darwin's account (variation, limited resources, differential reproduction, niches) sets the stage but is qualitative. It is silent on when and how strongly diversity changes, why change comes in bursts, why fat tails are everywhere, what triggers sudden radiations like the Cambrian radiation or the industrial revolutions, and why evolved systems are prone to collapse. Its weakest point is fitness itself: if fitness is the observed reproduction rate, then "survival of the fittest" says that whatever survives survives. A predictive theory must say how fitness *arises* from interactions among entities and with the environment, and how it changes as those interactions change.

A useful abstraction treats evolution as a three-step loop. First, a new entity appears, by migration, mutation or, most often, by combining entities that already exist. Second, it interacts with its environment (the existing entities and any physical resources) and either disappears or establishes itself. Third, if it persists, it joins the environment of everyone else, and the remaining entities relax toward a new equilibrium, which may involve further creations and losses. Step one drives the system away from equilibrium, steps two and three dissipate the disturbance. Writing $\sigma_i(t)$ for the state of entity $i$ (its abundance, or simply 1 if present and 0 if absent) and $M^{\alpha}_{ijk\ldots}(t)$ for interactions of type $\alpha$ among entities $i, j, k, \ldots$, the loop is a co-evolving pair

\begin{equation*}
\begin{aligned}
\frac{d}{dt}\sigma_i(t) &\sim F\!\left(M^{\alpha}_{ijk\ldots}(t),\, \sigma_j(t),\, \sigma_k(t), \ldots\right),\\
\frac{d}{dt}M^{\alpha}_{ijk\ldots}(t) &\sim G\!\left(M^{\alpha}_{ijk\ldots}(t),\, \sigma_j(t),\, \sigma_k(t), \ldots\right),
\end{aligned}
\tag{5.1}
\end{equation*}

where $F$ and $G$ are update functions, possibly stochastic, and the derivative stands for "change of state" rather than a true differential. Creation means $\sigma_i$ switches from 0 to a positive value; destruction means the reverse. Because the interactions (the boundary conditions of the state dynamics) move with the states, (5.1) can rarely be solved analytically, but it can be run as an algorithm.

**Combinatorial evolution** is the case where new things are made from old ones: entity 1 plus entity 2 yields entity 3. A positive entry $M_{312}$ records the **rule** that 3 can be formed from 1 and 2, and all rules together form the **rule table**. The idea goes back to Thurston's account of how the steam engine developed and to Schumpeter, who saw economic development as a sequence of disruptions: entrepreneurs combine existing means into new goods and methods, and the successful ones devalue or eliminate incumbents, a process he called **creative destruction**. In this view mainstream equilibrium economics, with fixed utility and production functions, describes only the quiet phases.

The second novelty, besides co-evolving boundaries, is that the phase space itself grows. Kauffman's **adjacent possible** comprises the states reachable from the present one in a single step. For a falling stone it is a single point; for a genome it is every mutant one step away; for a technology economy it is every product that can be assembled from what exists now. Each innovation enlarges it. Because the adjacent possible changes by combination and elimination, not arbitrarily, its growth can be studied statistically.

What can a science of evolution deliver? Not the next invention: nobody could have predicted photosynthesis, the vacuum tube or the internet protocols, or their cascading consequences. As in statistical mechanics, the target is the statistics: how large diversity changes are, how long equilibria and transitions last, how often cascades of extinction or innovation occur, how robust an ecosystem is to removing species, and which parameters separate qualitatively different phases.

## 5.2 Empirical signatures: bursts and recombination

Evolutionary systems usually have many metastable equilibria. Small perturbations decay, large ones push the system into another basin, and because entities depend on each other, a transition drags many of them along. The result is **punctuated equilibrium**: long periods of near-constant diversity interrupted by short episodes of massive turnover. The fossil record shows five great mass extinctions in the last 550 million years (the end-Permian event removed roughly nine tenths of marine species) and explosive radiations such as the Cambrian, and the distributions of diversity changes, species lifetimes and genus sizes have fat tails. Economic series behave similarly: year-to-year changes in patent counts, firm bankruptcies, firm sizes and GDP growth are fat-tailed. A Poisson process of independent births and deaths cannot produce such tails; correlated, cascading dynamics is needed. Flood peaks show the same kind of heavy tails (see [Statistical Hydrology](https://hydroclimatol.com/statistical-hydrology/)), and there too, ignoring them leads to underestimated risk. A further consequence of metastability is open-endedness: there is no evidence that evolution approaches a final, prescribed state.

The second signature is that novelty is combinatorial. Sexual reproduction is costly (only half the population bears offspring, and mating takes time and energy), yet it dominates multicellular life. One explanation is the Hill–Robertson effect: in an asexual population, two beneficial mutations arising in different lineages compete and one is lost, whereas recombination can unite them in one genome that outcompetes both. Experiments with bacterial strains that differ in how readily they exchange genes show that the recombining strain adapts better to a steadily changing environment. Technologies are modular in an even more obvious way: a phone is an assembly of battery, display and memory, each of which is an assembly of components, and the phone itself becomes a component of a home network. Ogburn argued that a culture's technological level is limited by the ingredients it already masters, and W. Brian Arthur's principles are that new technologies are assembled from existing ones and that each arrival speeds up further arrivals. Trade data confirm that product diversity is a precondition for further development and that economies drift toward more sophisticated products. Successful novelties are those useful as building blocks for still more combinations, which is why they can trigger cascades, and why they can also make older items obsolete.

## 5.3 Replicators and their limits

The classical tool for selection dynamics is the **replicator equation** for the relative abundances $x_i \in [0,1]$, $\sum_i x_i = 1$, of $N$ species:

\begin{equation*}
\frac{dx_i}{dt} = x_i\left[f_i(\mathbf x) - \phi(\mathbf x)\right], \qquad \phi(\mathbf x) = \sum_{j=1}^{N} x_j f_j(\mathbf x),
\tag{5.2}
\end{equation*}

where $f_i(\mathbf x)$ is the fitness of species $i$ (per capita growth rate, s⁻¹ or per generation), which may depend on all abundances (**frequency-dependent** selection), and $\phi$ is the mean fitness, which keeps the abundances normalized. Species fitter than average grow, the others shrink. Equation (5.2) can be read as a master equation for the occupation probabilities of types, with the fitnesses as transition rates. Different choices of $f_i$ generate the elementary evolutionary processes.

**Replication and competition.** With constant fitness, $f_i(\mathbf x) = f_i$, each individual of type $i$ copies itself at rate $f_i$ (schematically $Y_i \to 2Y_i$). If instead an encounter between types $i$ and $j$ lets $i$ reproduce with rate $p_{ij}$ (the payoff matrix of evolutionary game theory), fitness is linear in the abundances. The two cases give

\begin{equation*}
\frac{dx_i}{dt} = x_i\,(f_i - \phi) \qquad\text{and}\qquad \frac{dx_i}{dt} = x_i\Big(\sum_{j} p_{ij} x_j - \phi\Big), \quad \phi = \sum_{j,k} x_j\, p_{jk}\, x_k .
\tag{5.3}
\end{equation*}

In the first, the mean fitness rises toward the largest $f_i$ and only the fittest type survives. The second, the **linear replicator** or game-dynamical equation is the basis for evolutionarily stable strategies. Unlike (5.3) it allows several types to coexist in mutual dependence. The two-species **Lotka–Volterra** predator–prey system is an unnormalized version:

\begin{equation*}
\frac{dx_1}{dt} = x_1\,(f_1 + p_{12} x_2), \qquad \frac{dx_2}{dt} = x_2\,(f_2 + p_{21} x_1),
\tag{5.4}
\end{equation*}

with prey $x_1$ (intrinsic growth $f_1 > 0$, harmed by predators, $p_{12} < 0$) and predators $x_2$ (dying alone, $f_2 < 0$, fed by prey, $p_{21} > 0$). Its fixed point is $x_1^* = -f_2/p_{21}$, $x_2^* = -f_1/p_{12}$, around which populations cycle. Adding a dummy type and normalizing maps any Lotka–Volterra system with $n$ species to a replicator equation with $n+1$ types (Hofbauer), so the two frameworks are equivalent.

**Mutation.** If an offspring of type $j$ turns out to be of type $i$ with probability $q_{ij}$ ($\sum_i q_{ij} = 1$), selection and mutation combine in the **replicator–mutator equation**

\begin{equation*}
\frac{dx_i}{dt} = \sum_{j} q_{ij}\, f_j(\mathbf x)\, x_j - \phi\, x_i .
\tag{5.5}
\end{equation*}

With constant $f_j$ this is Eigen's **quasispecies equation** for self-replicating macromolecules and asexual organisms; with $f_j = \sum_k p_{jk}x_k$ it adds mutation to (5.3).

**Combination.** If $j$ turns into $i$ only when a catalyst $k$ is present, or $j$ and $k$ combine into $i$, the dynamics is quadratic, the **catalytic network equation**:

\begin{equation*}
\frac{dx_i}{dt} = \sum_{j,k} \alpha_{ijk}\, x_j x_k - x_i\,\phi, \qquad \phi = \sum_{i,j,k} \alpha_{ijk}\, x_j x_k ,
\tag{5.6}
\end{equation*}

where $\alpha_{ijk} \ge 0$ is the rate at which the pair $(j,k)$ produces $i$. Setting $\alpha_{ijk} = \delta_{ij} p_{ik}$ recovers (5.3), and $\alpha_{ijk} = q_{ij} p_{jk}$ recovers (5.5), so replication, competition and mutation are all special cases of combination. A rule behaves like a logical AND: $i$ appears only if both inputs are present. Rules can be linked into loops in which every member is produced by others in the loop. A set in which each member is produced by a combination of members is an **autocatalytic set**; it can sustain itself, which is why such sets are central to theories of the origin of life (the citric acid cycle is a catalytic cycle, though fed from outside). Linear or frequency-independent replicators cannot produce them, and their natural representation is a hypergraph or power graph (Chapter 4).

The replicator framework has four limits. Equation (5.6) is nonlinear, so trajectories are sensitive to initial conditions and practically unpredictable after a while, and with millions of species it is unmanageable. It assumes a well-stirred reactor with unlimited substrates. It needs a closed, prestated list of species and fitness functions: no measurement can give the fitness function of a species that has not appeared, so the equation loses its meaning when the first novelty appears. And it describes a single time scale, whereas real evolution separates fast population dynamics (relaxation within an equilibrium) from slow innovation and extinction (transitions between equilibria).

## 5.4 A general evolution algorithm

To keep what works (entities, rules, catalysis) and drop what fails (fixed species lists), generalize three things. Abundances become state vectors $\boldsymbol\sigma(t)$, with $\sigma_i = 0$ for absent entities and with resources and physical conditions included as entries. Rules become interaction tensors $M^{\alpha}_{ijk\ldots}$ of any order and several types $\alpha$ (one layer for production, another for destruction, as in "engine plus gasoline eliminates the horse-carriage trade"). And the dimension may be infinite, $N \to \infty$, to allow open-endedness. In discrete time the algorithm reads

\begin{equation*}
\begin{aligned}
\sigma_i(t+1) &= \sigma_i(t) + F\!\left(M^{\alpha}_{ijk\ldots}(t),\, \boldsymbol\sigma(t)\right) + \text{(spontaneous creation or loss)},\\
M^{\alpha}_{ijk\ldots}(t+1) &= M^{\alpha}_{ijk\ldots}(t) + G\!\left(M^{\alpha}_{ijk\ldots}(t),\, \boldsymbol\sigma(t)\right).
\end{aligned}
\tag{5.7}
\end{equation*}

The first line covers steps one and two of the loop: entities appear spontaneously (an exogenous jump of $\sigma_i$ from 0 to positive) or through active rules, and interact with what exists. $F$ need not be a formula; it can be any procedure saying how entities are combined or destroyed. The second line is step three: a surviving entity changes which interactions are in play for all others.

How can one specify interactions among infinitely many, mostly unborn entities? Two routes exist. In the **endogenous** route, $M$ is a fixed realization of a random tensor (for instance, each pair has a rule for some product with a small probability, as in an Erdős–Rényi network); the existing entities activate a region of it, and as they change they explore different regions. The rules are static, yet the *active* interactions co-evolve with the states. In the **ad hoc** route, the interactions of each newcomer are drawn from a distribution when it arrives, which is the approach of the linear models of Sections 5.7–5.9. Replicator dynamics is the special case of (5.7) with fixed $M$ and differential updates; all models below are other special cases.

## 5.5 Fitness landscapes

If fitness is just measured growth, it explains nothing, but it is still a useful local description. For $N$ species the abundance vector lives on an $(N-1)$-dimensional simplex, and each $f_i(\mathbf x)$ assigns a height to every point: a **fitness landscape**. Sewall Wright introduced the picture in 1932 with genotypes projected onto a plane, peaks and valleys marked by contours, and populations climbing toward peaks. In the Lotka–Volterra system (5.4) the prey's fitness falls linearly with predator numbers and the predator's rises with prey numbers; the landscapes are fixed planes, and the populations circle on a limit cycle. Such static landscapes give oscillations, but nothing open-ended, punctuated or critical.

### Kauffman's NK model

The NK model gives a single species a landscape of tunable roughness. The genotype is a string $s = (s_1, \ldots, s_N)$ of $N$ binary genes, and there is no distinction between genotype and phenotype. Fitness is the mean of gene contributions, each depending on its own state and on the states of exactly $K$ other genes (**epistasis**), recorded in a directed network $A$ with $A_{ij} = 1$ when gene $j$ affects gene $i$:

\begin{equation*}
F(s) = \frac{1}{N}\sum_{i=1}^{N} f(s_i), \qquad f(s_i) = R\!\left(s_i,\, \{s_j \mid A_{ij} = 1\}\right),
\tag{5.8}
\end{equation*}

where $R: \{0,1\}^{K+1} \to [0,1]$ is a lookup table, usually filled with independent uniform random numbers, one for each of the $2^{K+1}$ input patterns of each gene. Point mutations define the metric: genotypes are corners of an $N$-dimensional hypercube, neighbors differ in one bit, and distance is the Hamming distance. A **local maximum** is a genotype fitter than all $N$ neighbors.

The dynamics separates time scales. Mutations are rare; when one occurs, a fitter mutant takes over the whole population quickly, and a less fit one is lost. The species therefore sits on one corner and performs an **adaptive walk**: propose a random one-bit flip, accept if fitness increases. The walk ends at a local peak. With $K = 0$ each gene contributes independently, the landscape is smooth with a single peak, and walks are long. As $K$ grows the landscape becomes rugged, peaks multiply, and walks become short and end on mediocre peaks. At $K = N-1$ neighboring fitnesses are independent and the landscape is maximally rugged (Section 5.14 works this out). Taken as dynamics, the NK model is modest: it climbs and stops.

It becomes interesting with several coupled species. In the **NKCS model** each gene of a species also depends on $C$ genes of each of $S$ other species, so a mutation that helps one species changes the landscape of others. Species are updated in turn, and the system is at rest only when all species sit on local peaks simultaneously. One mutation can trigger a **co-evolutionary avalanche** of adaptations. Rugged landscapes (large $K$) stop avalanches quickly (a frozen regime); smooth landscapes give long walks that keep disturbing the partners, and avalanches never end (a chaotic regime). Between them lies a critical $K_c$, which grows roughly with the coupling $C S$; there avalanche sizes are power-law distributed and, in simulations, mean fitness is highest. If species could tune their couplings to maximize fitness, ecosystems would sit near criticality, which is an attractive (though unproven) story for fat-tailed extinction records. The NK optimization problem is also NP-complete for $K \ge 2$.

### NK landscapes as spin glasses

The Ising model (Chapter 3) describes spins $\sigma_i \in \{-1, +1\}$ with symmetric couplings $M_{ij}$ (positive for ferromagnetic, negative for antiferromagnetic) and external fields $h_i$:

\begin{equation*}
H(\boldsymbol\sigma) = -\sum_{i<j} M_{ij}\,\sigma_i \sigma_j - \sum_i h_i \sigma_i, \qquad p(\boldsymbol\sigma \mid \beta) = \frac{e^{-\beta H(\boldsymbol\sigma)}}{\sum_{\boldsymbol\sigma'} e^{-\beta H(\boldsymbol\sigma')}},
\tag{5.9}
\end{equation*}

where $\beta = 1/(k_B T)$ is the inverse temperature. The ferromagnet on a lattice of dimension $d \ge 2$ orders below a critical temperature (magnetization $m = \langle\sigma\rangle \ne 0$) and disorders above it; in $d = 1$ there is no transition. If the couplings are random with both signs (Edwards–Anderson model), low temperatures produce a **glassy phase**: a rugged energy landscape with many local minima in which relaxation after removing a field is orders of magnitude slower than in ordinary phases, because the system is trapped in valleys and hops between them. With $\sigma_i = 1 - 2s_i$ and contributions $f_i = \tfrac12\sum_j M_{ij}\sigma_i\sigma_j + h_i\sigma_i$ for genes on a lattice,

\begin{equation*}
F(\boldsymbol\sigma) = \frac{1}{N}\sum_i f_i = \frac{1}{N}\Big(\sum_{i<j} M_{ij}\sigma_i\sigma_j + \sum_i h_i \sigma_i\Big) = -\frac{H(\boldsymbol\sigma)}{N},
\tag{5.10}
\end{equation*}

so maximizing NK fitness is minimizing a spin-glass energy. The difference is the dynamics: the NK walk is a zero-temperature process that never accepts a worse genotype, whereas spin models accept uphill moves with Boltzmann probability. Both end in frustrated configurations set by the roughness of their landscapes.

### Learning curves from rugged design spaces

The same logic explains empirical laws of technological progress. Moore's observation that a technology's unit cost falls exponentially, combined with exponential growth of cumulative production in early phases, gives Wright's **learning curve**, a power law in cumulative production $n$:

\begin{equation*}
y(t) \propto e^{-a t}, \qquad n(t) \propto e^{g t} \quad\Longrightarrow\quad y \propto n^{-\gamma}, \quad \gamma = \frac{a}{g},
\tag{5.11}
\end{equation*}

where $y$ is the unit cost (scaled to $[0,1]$), $a$ and $g$ are rates (yr⁻¹) and $\gamma$ is the learning exponent. Why a power law? Take a one-component technology: each produced unit comes with one attempt to redesign it, the attempt draws a new cost uniformly from $[0,1]$, and the new design is kept only if cheaper. An improvement happens with probability $y$ and on average halves the cost, so

\begin{equation*}
\frac{dy}{dn} = -\frac{y^2}{2} \quad\Longrightarrow\quad y(n) = \frac{y_0}{1 + y_0 n/2} \sim \frac{2}{n},
\tag{5.12}
\end{equation*}

Wright's law with exponent 1. Real products have many components whose designs depend on each other, recorded in a **design structure matrix** $D$ ($D_{ij} = 1$ if redesigning $j$ forces a redesign of $i$). The total cost is $y = \sum_i y_i$, and each redesign attempt redraws the cost of a component and of all components that depend on it, accepted only if the total falls, exactly an NK walk with $D$ in the role of the epistatic network. The solution is

\begin{equation*}
y(n) \sim n^{-1/d^*},
\tag{5.13}
\end{equation*}

where $d^*$ is the smallest number of components (itself included) that must change together when one component is redesigned, the minimal out-degree of $D$. Tightly coupled designs improve more slowly; modular designs learn faster.

## 5.6 Bak–Sneppen: self-organized punctuation

The Bak–Sneppen model strips co-evolution on landscapes to its core and, unlike the NKCS model, needs no tuning. Each of $N$ species sits on a local fitness peak and must cross a barrier $B_i \in [0,1]$ to reach a better one. Barrier crossing is thermally activated, so the waiting time is

\begin{equation*}
\tau_i \propto \exp\!\left(\frac{B_i}{\mu}\right), \qquad i^* = \arg\min_i B_i, \qquad B_{i^*},\, B_{j \in \text{partners}(i^*)} \leftarrow U(0,1),
\tag{5.14}
\end{equation*}

where $\mu$ is a small mutation parameter common to all species and $U(0,1)$ is a fresh uniform random number. Because waiting times differ exponentially, the least-protected species (smallest $B_i$) is almost certain to move next, so the update is extremal: that species and its $S$ partners receive new barriers. When a species changes, the landscapes of its ecological partners change too, so their barriers are redrawn (partners of partners are unaffected). In the classic version species sit on a ring with $S = 2$ nearest neighbors.

Early on the minimum barrier is near zero, new values are almost always larger, and the lowest barrier climbs. Gradually, more of the redrawn values fall below the current minimum and are selected again soon after. In the steady state almost all barriers lie above a threshold $B_c \approx 0.667$ for the ring with two neighbors, and activity proceeds in **avalanches**: a chain of updates while some barrier sits below the threshold, followed by a quiet stretch. In real time (5.14), the avalanches are bursts of rapid change and the quiet stretches are long equilibria; the number of mutations per time window is power-law distributed. The model is a self-organized critical system in the sense of Chapter 1 and the sandpile of Chapter 3: the minimum barrier plays the role of the sandpile slope, rising until the system hovers at criticality (Figure 5.1). It lacks speciation, external stress and genuine extinction, which later variants added to match fossil lifetimes and genus sizes.

```{code-cell} python
:tags: [hide-input]
# Bak-Sneppen model on a ring with two neighbors: barrier gap and steady-state distribution.
rng = np.random.default_rng(5)
N, T = 200, 200_000
B = rng.random(N); bmin = np.empty(T)
for t in range(T):
    i = int(np.argmin(B)); bmin[t] = B[i]
    B[[i - 1, i, (i + 1) % N]] = rng.random(3)       # selected species and its two partners
gap = np.maximum.accumulate(bmin)                    # largest minimum barrier seen so far
glue("bs_gap", float(gap[-1]), display=False); glue("bs_above", float(100 * np.mean(B > gap[-1] - 0.02)), display=False)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
s = np.arange(1, T + 1)
axa.plot(s[::40], bmin[::40], ".", ms=1.5, color=c1, alpha=0.4, label="minimum barrier")
axa.plot(s, gap, color=c2, lw=1.6, label="gap (running maximum)")
axa.set(xscale="log", xlabel="Update step", ylabel="Barrier", title="(a) Self-organization of the gap")
axa.legend(fontsize=9, loc="upper left", markerscale=6)
axb.hist(B, bins=25, range=(0, 1), density=True, color=c1, alpha=0.6)
axb.axvline(gap[-1], color=c2, ls="--", lw=1.4, label=f"gap = {gap[-1]:.3f}")
axb.set(xlabel="Barrier", ylabel="Density", title=f"(b) Barriers after {T:,} steps"); axb.legend(fontsize=9)
plt.show()
```

*Figure 5.1. Bak–Sneppen model with 200 species on a ring. (a) The minimum barrier selected at each step (dots) and its running maximum, the gap (line). The gap climbs in jumps, each followed by an avalanche of updates below it, and saturates at {glue:text}`bs_gap:.3f`, close to the critical value of about 0.667. (b) In the steady state the barrier distribution is nearly uniform above the threshold and almost empty below it; {glue:text}`bs_above:.0f`% of species lie above the gap minus 0.02.*

How do these landscape models handle the adjacent possible? In the NK model it is tiny and explicit: the current genotype plus its $N$ one-bit mutants, $N + 1$ options, of which the fixed random landscape selects one. In Bak–Sneppen the next step changes some $S + 1$ species (any of $\binom{N}{S+1}$ groups in principle) to values in $[0,1]^{S+1}$, again chosen by random numbers. In both, the landscape is random and given, so they say little about how systems *construct* their adjacent possible. In the language of (5.7) they have static interactions; only the states move.

## 5.7 Linear catalytic networks and the Jain–Krishna model

Farmer and colleagues simulated polymer chemistry with catalysis: at equilibrium short polymers dominate, but when the system is fed with substrate, an autocatalytic network emerges spontaneously that "digests" the inflow, a proto-metabolism; with slow mutations added, the network shows long stasis broken by reorganizations. The Jain–Krishna model captures this with linear interactions. Consider species $i$ formed from abundant, buffered reactants $A + B \to i$ only when a catalyst $j$ is present. With buffered reactants and a negligible uncatalyzed rate, the production of $i$ is proportional to the catalyst concentration, and the relative abundances obey

\begin{equation*}
\frac{dx_i}{dt} = \sum_{j} M_{ij}\,x_j - x_i \sum_{k,j} M_{kj}\,x_j , \qquad \mathbf y(t) = e^{Mt}\mathbf y(0) = \sum_i d_i\, e^{\lambda_i t}\, \mathbf v_i , \qquad \mathbf x^* = \frac{\mathbf v_1}{\sum_k v_{1k}},
\tag{5.15}
\end{equation*}

where $M_{ij} = 1$ if $j$ catalyzes the production of $i$ (a directed link $j \to i$, no self-loops) and the second term keeps $\sum_i x_i = 1$; a dilution rate would only rescale time. The second expression is the solution without normalization, expanded in eigenvectors $\mathbf v_i$ of $M$ with eigenvalues $\lambda_i$ and coefficients $d_i$, and the third is the normalized attractor reached as $t \to \infty$. $M$ is nonnegative, so by the Perron–Frobenius theorem its largest eigenvalue $\lambda_1$ is real and its eigenvector $\mathbf v_1$ is nonnegative. The attractor is the eigenvector centrality of the catalytic network (Chapter 4): abundance is a topological property.

The slow time scale adds selection. After the fast dynamics has settled, the species with the smallest $x_k^*$ (ties broken at random) goes extinct: row and column $k$ of $M$ are cleared. A newcomer takes its slot, and each link $k \to i$ and $i \to k$ is set with probability $p$. The fast dynamics is solved again, the least fit removed again, and so on. **Diversity** is the number of species with nonzero abundance, $D(T) = \sum_i \Theta(x_i^*(T))$, where $\Theta$ is the Heaviside step function.

Cycles control everything. Any closed directed loop of catalysis is an **autocatalytic cycle**, and no autocatalytic set lacks one. Within a weakly connected component, the strongly connected part forms the cycles, and together with its out-component (species catalyzed by members, but feeding nothing back) it forms the autocatalytic set; species upstream in the in-component belong to neither. Elementary linear algebra gives the key result:

\begin{equation*}
\lambda_1 = 0 \ \text{ if } M \text{ has no directed cycle}, \qquad \lambda_1 \ge 1 \ \text{ if it has at least one}.
\tag{5.16}
\end{equation*}

Without cycles $M$ is nilpotent, abundances flow "downstream" and grow only polynomially, and the attractor sits on the ends of the longest chains. With cycles, members of the autocatalytic set grow like $e^{\lambda_1 t}$ and after normalization everything else vanishes.

The model starts with mean degree $m = p(N-1) \ll 1$, far below the percolation threshold, so the network is a forest and diversity is low and fluctuating. A two-cycle eventually forms; since each newcomer closes one with probability about $(N-1)p^2$, this takes of order $N/m^2$ steps. At that moment $\lambda_1$ jumps from 0 to 1, the members of the new set become immune to selection (their $x^* > 0$), and every newcomer that attaches to the set is protected too. The set grows until it spans all $N$ species. From then on the least fit species must be removed from inside the set. Usually it lies on the periphery and nothing happens, but sometimes it lies on the core cycle; then the core breaks, and if no other cycle exists, diversity crashes to its initial level, a **mass extinction**, before a new cycle seeds the next boom (Figure 5.2). The systemic importance of species $i$ is measured by the **keystone index**

\begin{equation*}
K_i = \frac{\lambda_1 - \lambda_1^{(-i)}}{\lambda_1},
\tag{5.17}
\end{equation*}

where $\lambda_1^{(-i)}$ is the Perron–Frobenius eigenvalue of $M$ with row and column $i$ removed. Members of the core cycle have $K_i$ near 1, peripheral species near 0. Crashes occur when a keystone species happens to be the least fit.

A competitive variant draws link weights uniformly from $[-1, 1]$ and allows self-decay $M_{ii} \in [-1, 0]$; to keep abundances nonnegative the dynamics becomes

\begin{equation*}
\frac{dx_i}{dt} = \begin{cases} f_i & \text{if } x_i > 0 \text{ or } f_i \ge 0,\\ 0 & \text{if } x_i = 0 \text{ and } f_i < 0, \end{cases} \qquad f_i = \sum_j M_{ij}x_j - x_i\sum_{k,j}M_{kj}x_j ,
\tag{5.18}
\end{equation*}

and the Perron–Frobenius theorem no longer applies. The same booms and crashes appear, with a twist: newcomers with mostly positive links attach more easily to the growing set, so the explosive phase is marked by a rise in positive links. Cooperation emerges from selection alone. In this model fitness is not a property of a species but of its place in the network's feedback loops.

```{code-cell} python
:tags: [hide-input]
# Jain-Krishna model: N = 100 species, link probability p = 0.0025.
from scipy.sparse.csgraph import connected_components
rng = np.random.default_rng(1)
N, p, T = 100, 0.0025, 6000
M = (rng.random((N, N)) < p).astype(float); np.fill_diagonal(M, 0)
x = np.ones(N) / N; D = np.zeros(T, int); lam = np.zeros(T)
with np.errstate(all="ignore"):                      # silence spurious BLAS warnings on tiny numbers
    for t in range(T):
        if np.bincount(connected_components(M, connection="strong")[1]).max() == 1:
            v = np.ones(N)                           # no cycle: support on ends of the longest paths
            while (w := M @ v).sum() > 0: v = w
            x = v / v.sum()
        else:                                        # cycle: Perron-Frobenius vector by shifted power iteration
            y = x + 1e-3
            for _ in range(120): y = y + M @ y; y /= y.sum()
            lam[t] = (M @ y).sum(); x = np.where(y > 1e-9, y, 0.0)
        D[t] = (x > 0).sum()
        k = rng.choice(np.flatnonzero(x <= x.min() + 1e-12))   # least-fit species is replaced
        M[k, :] = rng.random(N) < p; M[:, k] = rng.random(N) < p; M[k, k] = 0
t_acs = int(np.argmax(lam > 0)); t_full = int(np.argmax(D == N)); t_crash = t_full + int(np.argmax(D[t_full:] < 10))
for name, val in (("jk_acs", t_acs), ("jk_full", t_full), ("jk_crash", t_crash), ("jk_after", D[t_crash])):
    glue(name, int(val), display=False)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
axa.plot(D, color=c1, lw=0.9); axb.plot(lam, color=c2, lw=0.9)
axa.set(xlabel="Selection step T", ylabel="Diversity D(T)", title="(a) Diversity")
axb.set(xlabel="Selection step T", ylabel=r"$\lambda_1$", title="(b) Perron–Frobenius eigenvalue")
for ax in (axa, axb):
    for tt in (t_acs, t_full, t_crash): ax.axvline(tt, color=ink2, ls=":", lw=1)
plt.show()
```

*Figure 5.2. Jain–Krishna model with 100 species and link probability 0.0025, imagined as a microbial community in a wetland in which each species' products support others. (a) Diversity stays low while the catalytic network is a forest. The first autocatalytic cycle forms at step {glue:text}`jk_acs`, and the set grows until it spans all species at step {glue:text}`jk_full`. At step {glue:text}`jk_crash` the least-fit species is a keystone member of the core, and diversity collapses to {glue:text}`jk_after` before a new cycle rebuilds it. (b) The largest eigenvalue jumps from 0 to 1 at the appearance of the first cycle and falls back when the last cycle is broken, as (5.16) requires.*

## 5.8 Positivity as the only nonlinearity: the edge of chaos

Living systems are stable under normal conditions yet adapt quickly when conditions change. A popular explanation is that they sit at the **edge of chaos** (Chapter 1), between an ordered regime that keeps them reliable and a chaotic one that explores state space quickly. Why they should get there, and how they would switch, is less clear. A model with linear interactions plus one nonlinear ingredient, that abundances cannot be negative, gives an answer. Species $i$ is promoted by $j$ when $M_{ij} > 0$ and suppressed when $M_{ij} < 0$; off-diagonal entries are nonzero with probability $p$ and drawn from a uniform or normal distribution; each species decays at rate $D = -M_{ii} > 0$; and $\varphi_i$ is a constant inflow. With the fixed point $\mathbf x^*$ defined by $\varphi_i = -\sum_j M_{ij}x_j^*$,

\begin{equation*}
\frac{dx_i}{dt} = \sum_j M_{ij}\,x_j + \varphi_i = \sum_j M_{ij}\,(x_j - x_j^*), \qquad x_i(t) \ge 0 \ \text{ for all } i, t, \qquad \Lambda = \lim_{t\to\infty} \frac{1}{t}\,\ln\frac{\lVert\delta\mathbf x(t)\rVert}{\lVert\delta\mathbf x(0)\rVert},
\tag{5.19}
\end{equation*}

Since $M$ has entries of both signs, nothing guarantees that $\mathbf x^*$ is nonnegative. When a trajectory drives $x_i$ to zero, the constraint holds it there as long as its derivative is negative, and it rejoins when the derivative turns positive. Between such events the **active set** $S_m$ of species with $x_i > 0$ is fixed and the dynamics is linear with the submatrix $M^{S_m}$, so the trajectory is a sequence $S_0 \to S_1 \to S_2 \to \cdots$ of linear pieces: a **sequentially linear model**. Each piece has its own fixed point, stable or not according to the eigenvalues of $M^{S_m}$. The relevant measure is the maximal **Lyapunov exponent** $\Lambda$ in (5.19), the asymptotic exponential rate at which nearby trajectories separate ($\Lambda > 0$ chaotic or unstable, $\Lambda < 0$ convergent, $\Lambda = 0$ the edge of chaos). For a linear system $d\mathbf x/dt = M\mathbf x$ the Lyapunov spectrum is the set of real parts of the eigenvalues, so $\Lambda = \max_i \operatorname{Re}\lambda_i(M^{S_m})$.

A trajectory heading for an unstable or inaccessible fixed point hits the boundary, a species switches off, and the reduced system may be stable; approaching its fixed point, the species may switch on again. The result can be a fixed point, divergence, or a periodic cycle through a sequence of active sets, a **global attractor**, and many global attractors can coexist for the same $M$, selected by initial conditions or large perturbations. Without positivity, random-matrix theory (Girko's circular law, Chapter 4) places the eigenvalues in a disk of radius $\rho \approx \sigma\sqrt{Np}$ (where $\sigma$ is the standard deviation of the nonzero off-diagonal entries) centered at $-D$, so the linear system is stable for $D > \rho$, unstable for $D < \rho$, and at the edge of chaos only at the single point $D = \rho$. With positivity, an unstable system sheds species until the active submatrix has $\Lambda \approx 0$, and the first species to go are those with the strongest interactions, which shrinks the effective radius. The system therefore tunes itself to $\Lambda = 0$ over a whole window $D_{\min} < D < D_{\max}$, below which some abundances diverge and above which a stable limit cycle is reached. The edge of chaos is inflated from a point to a region. A cell able to adjust degradation rates could then switch among expression modes of one fixed regulatory network, a possible mechanism for differentiation.

## 5.9 Collapse and systemic risk

Linear models cannot create novelty by combination, but they describe extinction well. In the Solé–Manrubia model each species is present or absent, $\sigma_i \in \{0,1\}$, interactions $M_{ij} \in [-1,1]$ give the effect of $j$ on $i$, and a species survives only if its net support exceeds a threshold $h$:

\begin{equation*}
\sigma_i(t+1) = \Theta\!\Big(\sum_j M_{ij}\,\sigma_j(t) - h\Big), \qquad M_{ik} = M_{jk} + \xi_{ik}, \quad M_{ki} = M_{kj} + \xi_{ki}, \quad \xi \sim U(-\epsilon, \epsilon).
\tag{5.20}
\end{equation*}

Each step applies the threshold rule to all species, then mutates one random incoming link per species to a new uniform value, then refills each empty niche $i$ with a copy of a random survivor $j$ whose interactions are perturbed as in the second part of (5.20). For $h = 0$ the model shows long quiet phases broken by extinction cascades that can remove most species, with an approximately power-law distribution of extinction sizes. For other $h$ the power law disappears, so criticality here requires tuning $h$ and is not self-organized. The power law is insensitive to details (binary weights, sparse matrices, even no mutation), an instance of universality (Chapter 3): if real evolution is critical, identifying its universality class matters more than getting every interaction right. Because invaders establish within a few generations, the model is arguably more ecological than evolutionary.

Financial contagion follows the same logic. Banks with capital $x_i(t)$ are linked by contracts, with $L_{ij}$ the amount bank $i$ owes bank $j$. A bank whose capital falls below a threshold defaults and stops paying, and its creditors lose:

\begin{equation*}
x_j(t+1) = x_j(t) - \sum_{i \in \text{defaulted at } t} L_{ij},
\tag{5.21}
\end{equation*}

which may push them below the threshold in turn. Cascades with roughly power-law losses follow, depending on the network. Ecosystems have been filtered by long selection for robustness; financial systems shielded by "too big to fail" have not, which is why regulators need a keystone index for banks, such as the DebtRank of Chapter 4.

## 5.10 Combinatorial growth and the creative phase transition

Now let new entities arise from pairs. Entities are present or absent; the production table $M^+_{ijk} = 1$ if $j$ and $k$ together can produce $i$. Place rules at random, with **rule density** $r$: the system has $rN$ productive pairs, so a randomly chosen pair is productive with probability $rN/\binom{N}{2} \approx 2r/N$. The adjacent possible at time 0, starting from $n_0$ existing entities, is the number of producible entities not yet present:

\begin{equation*}
\Delta n_0 \approx \frac{r\,n_0^2}{N}\left(1 - \frac{n_0}{N}\right),
\tag{5.22}
\end{equation*}

where $r n_0^2/N$ is the expected number of productive pairs among the $n_0^2/2$ available pairs and the bracket removes those whose product already exists. At later steps only pairs involving the newly added entities are new, so

\begin{equation*}
\Delta n_{t+1} = \frac{r}{N}\left(1 - \frac{n_{t+1}}{N}\right)\left(n_{t+1}^2 - n_t^2\right), \quad n_{t+1} = n_t + \Delta n_t, \qquad \Delta x_{t+1} = r\,(1 - x_{t+1})\,(x_{t+1}^2 - x_t^2),
\tag{5.23}
\end{equation*}

where the second form uses $x_t = n_t/N$. The size $N$ drops out, so the model holds for arbitrarily large, open-ended systems and has a single parameter besides the initial condition. A mean-field estimate of the final diversity $x_\infty$ uses the asymptotic ratio $\zeta = \lim_{t\to\infty}\Delta x_{t+1}/\Delta x_t$. Since $x_{t+1}^2 - x_t^2 = \Delta x_t(2x_t + \Delta x_t)$, (5.23) gives $\zeta = 2r x_\infty (1 - x_\infty)$, and treating the increments as a geometric series gives $x_\infty - x_0 = \Delta x_0/(1-\zeta)$. Together,

\begin{equation*}
(x_\infty - x_0)\left[1 - 2r\,x_\infty(1 - x_\infty)\right] = r\,x_0^2\,(1 - x_0),
\tag{5.24}
\end{equation*}

a cubic in $x_\infty$, solvable by Cardano's formula. For small $r$ it has one admissible root, which moves smoothly with $x_0$. Above a critical rule density, $r_c \approx$ {glue:text}`ct_rc:.1f` for this closure, it has three, and the physical solution must jump from the low branch to the high branch as $x_0$ increases: a discontinuous **creative phase transition** between a nearly barren phase and an almost fully diversified one (Figure 5.3). The curves resemble the isotherms and Maxwell construction of the van der Waals gas, which is also governed by a cubic.

The transition generalizes percolation. If each entity were made from just one other entity, $M^+$ would reduce to a random directed graph of Erdős–Rényi type, and starting from any seed the reachable diversity would be its strongly connected component plus out-component; the creative and percolation thresholds coincide, and the process is the SI epidemic of Chapter 4, in which the final infected fraction does not depend critically on how many nodes were infected initially. With pairwise rules, a new feature appears: at fixed $r$ above the critical point, final diversity jumps as a function of *initial* diversity. Too few ingredients and combination stalls; enough of them and it runs away.

```{code-cell} python
:tags: [hide-input]
# Creative phase transition: iterated recurrence (5.23), random rule tables, and the cubic closure (5.24).
def x_final(r, x0, steps=4000):
    x, dx = x0, r * x0**2 * (1 - x0)
    for _ in range(steps):
        xn = min(x + dx, 1.0); dx = r * (1 - xn) * (xn**2 - x**2); x = xn
        if dx < 1e-12: return x
    return x
def simulate(r, x0, N, rng):                          # random production table with r*N productive pairs
    i, j = rng.integers(0, N, (2, r * N)); k = (j + rng.integers(1, N, r * N)) % N
    s = np.zeros(N, bool); s[rng.choice(N, int(x0 * N), replace=False)] = True
    while (new := s.copy()).any():
        new[i[s[j] & s[k]]] = True
        if new.sum() == s.sum(): return s.mean()
        s = new
def n_roots(r, x0):                                   # admissible roots of the cubic (5.24) in (0, 1)
    c = np.polymul([1, -x0], [2 * r, -2 * r, 1]); c[-1] -= r * x0**2 * (1 - x0)
    z = np.roots(c); return np.sum((np.abs(z.imag) < 1e-9) & (z.real > 0) & (z.real < 1))
rc = next(r for r in np.arange(1.0, 3.0, 0.02) if any(n_roots(r, x0) == 3 for x0 in np.linspace(0.002, 0.4, 200)))
rng = np.random.default_rng(2)
x0s, x0d, rs = np.linspace(0.01, 0.6, 120), np.linspace(0.05, 0.55, 11), np.linspace(0, 15, 301)
x2 = np.array([x_final(2, x0) for x0 in x0s])
glue("ct_rc", float(rc), display=False); glue("ct_jump", float(x0s[np.argmax(np.diff(x2)) + 1]), display=False)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
for r, col in ((1, c3), (2, c1), (3, c2)):
    axa.plot(x0s, [x_final(r, x0) for x0 in x0s], color=col, lw=1.5, label=f"r = {r}")
    axa.plot(x0d, [simulate(r, x0, 3000, rng) for x0 in x0d], "o", ms=4, color=col, mfc="none")
for x0, col in ((0.02, c2), (0.05, c1), (0.1, c3)):
    axb.plot(rs, [x_final(r, x0) for r in rs], color=col, lw=1.5, label=f"$n_0/N$ = {x0}")
axa.set(xlabel=r"Initial diversity $n_0/N$", ylabel=r"Final diversity $n_\infty/N$", title="(a) Final versus initial diversity")
axb.set(xlabel="Rule density r", ylabel=r"Final diversity $n_\infty/N$", title="(b) Final diversity versus rule density")
axa.legend(fontsize=9, loc="lower right"); axb.legend(fontsize=9, loc="center right")
plt.show()
```

*Figure 5.3. Creative phase transition, imagined as a regional water-management toolkit in which new practices arise from pairs of existing ones (say, soil-moisture sensing plus deficit irrigation). (a) Final against initial diversity from the recurrence (5.23) (lines) and from simulations with random production tables of 3000 entities (circles). For $r = 1$ the response is smooth; for $r = 2$ final diversity jumps near $n_0/N \approx$ {glue:text}`ct_jump:.2f`; for $r = 3$ even a small seed suffices. (b) Final diversity against rule density for three initial diversities: below a threshold that falls as the seed grows, combination stalls; above it the system fills almost the whole space of entities.*

## 5.11 Building technologies from logic gates

Arthur and Polak simulated how technology can "bootstrap itself" from primitives. The pool starts with constant signals (0 and 1) and NAND gates (output 0 only if both inputs are 1). At each step a few (between 2 and 12) technologies are drawn from the pool and wired together at random; the truth table of the new circuit is computed and compared with an external list of useful functions (negation, implication, $k$-bit adders and comparators, multi-way XOR and AND, and so on). A circuit that implements a listed function is added to the pool as a new building block; otherwise it is discarded. A new circuit that does a listed job with fewer parts replaces the old one, and parts needed only by the replaced circuit become obsolete, so replacements cascade: creative destruction in miniature.

The striking result is speed. Within a few hundred thousand steps the model finds circuits such as eight-bit adders, which have 16 inputs and 9 outputs. The number of Boolean functions with $n$ inputs and $m$ outputs is

\begin{equation*}
\mathcal N(n, m) = \left(2^m\right)^{2^n},
\tag{5.25}
\end{equation*}

which for $n = 16$, $m = 9$ is about $10^{177\,554}$; random search would never hit the adder. It is found only because simpler stepping stones (adders for two and four bits) are listed and retained. Modularity plus selection of intermediate steps makes exploration efficient, a lesson that also holds for biological evolution of complex traits. The list of desired functions is imposed from outside, which is reasonable for engineered technology but means the environment does not co-evolve: once every listed function is met, evolution stops.

## 5.12 Production, destruction and the CCC model

None of the models so far is simultaneously **co-evolving** (entities and interactions shape each other), **combinatorial** (novelty from combination) and **critical** (fat tails without tuning): NK needs tuning and lacks combination, Jain–Krishna lacks combinatorial innovation, the creative-transition model lacks extinction, and Arthur–Polak uses a fixed external fitness. The critical combinatorial co-evolution (**CCC**) model joins them using the simplest nonlinear rules, pairwise production and destruction. Alongside the production table $M^+$, a destruction table $M^-_{ijk} = 1$ records that the combination of $j$ and $k$ eliminates $i$ (engine plus fuel eliminates the carriage). Each rule is present with probability $r^\pm/\binom{N}{2}$, so $r^+$ and $r^-$ are the mean numbers of productive and destructive pairs per entity, and both tables are fixed once drawn. The balance of active rules acts as a fitness:

\begin{equation*}
f_i(t) = \sum_{j,k} \left(M^+_{ijk} - M^-_{ijk}\right)\sigma_j(t)\sigma_k(t) = N_i^{\text{prod}}(t) - N_i^{\text{dest}}(t), \qquad \sigma_i(t+1) = \begin{cases} 1 & f_i(t) > 0,\\ 0 & f_i(t) < 0,\\ \sigma_i(t) & f_i(t) = 0, \end{cases} \qquad \text{then } \sigma_i \to 1 - \sigma_i \text{ with probability } p ,
\tag{5.26}
\end{equation*}

where a rule is active if both inputs exist, entities are updated in random order, and the small spontaneous flip rate $p \ll 1/N$ is the driving (an immigrant species, an imported idea).

Runs of the CCC model look punctuated: long stretches in which the set of existing entities barely changes, separated by chaotic periods in which many entities appear and disappear and diversity swings widely. The durations of quiet and chaotic phases and the sizes of diversity changes have approximately power-law distributions. These patterns survive many changes: larger rule sets ($K$-ary combinations with $K > 1$; with $K = 1$ the model is linear and punctuation disappears), finite lifetimes, scale-free numbers of rules per entity, asymmetric weight of destruction, resource limits, parallel or sequential updating, modular rule tables, destruction tied to replacing one's precursors, and boundedly rational acceptance of updates. Punctuation appears over a broad region of the $(r^+, r^-)$ plane; only if production or destruction strongly dominates does the system freeze into a full or nearly empty state. With $p = 0$ the system settles into a rest state; flipping one entity then triggers a cascade whose size and duration are approximately power-law distributed, as for sandpile avalanches. The model is thus self-organized critical, and like Bak–Sneppen it relaxes a perturbed balance through cascades, but it also has explicit extinction and lets fitness (5.26) change as other entities come and go. Mapped onto a spin model, its mean-field solution shows a discontinuous order–disorder transition and reproduces the statistics of fossil diversity, bacterial metabolic activity and GDP growth.

The rule tables are like the laws of chemistry: fixed and mostly unknown (the water rule existed before anyone combined hydrogen and oxygen), while what we observe is the active part. A production $I$ (output $i$ from inputs $j, k$) is active when $\pi_I(t) = \sigma_i(t)\sigma_j(t)\sigma_k(t) = 1$. The **active production network** links production $I$ to production $J$ when both are active and the output of $I$ is an input of $J$:

\begin{equation*}
A_{IJ}(t) = \pi_I(t)\,\pi_J(t)\;\mathbb 1\!\left[\text{output of } I \in \text{inputs of } J\right].
\tag{5.27}
\end{equation*}

As in Jain–Krishna, the chaotic phases have acyclic production networks ($\lambda_1 = 0$), and the transition to an equilibrium coincides with the Perron–Frobenius eigenvalue of $A(t)$ jumping from 0 to at least 1, when a mutually sustaining cycle of productions forms. Cycle members are keystone productions; destroying them requires destruction to outweigh the abundant production around them, so equilibria are robust to most perturbations. Occasionally a spontaneous flip hits a keystone, the cycle breaks, and the system either falls back on another existing cycle or enters a chaotic phase until a new cycle forms: Schumpeter's business cycles as alternations of cyclic and acyclic production networks.

The CCC model contains the earlier models as special cases or close relatives. Without destruction and driving ($r^- = 0$, $p = 0$) it is the creative-transition model. Jain–Krishna, Solé–Manrubia and sequentially linear models change their interaction matrices explicitly (by random replacement, copying or positivity), whereas in the CCC model the rules are fixed and the cloud of existing entities drifts through the infinite rule table, activating different parts; projected onto productions, the cycle and keystone dynamics are the same. Like NK models, it is a spin-glass-like system solvable in mean field.

## 5.13 Economic complexity and product diversity

Economies offer the best data for testing these ideas: trade statistics record, year by year, which country exports which product. Producing a product needs components, which are tradable, and **capabilities** (skills, institutions, infrastructure, regulations), which mostly are not; exports reveal the capabilities a country has. Let $x_{cp}$ be the export value (US dollars) of product $p$ by country $c$. The **revealed comparative advantage** $\mathrm{RCA}_{cp}$ compares the share of $p$ in $c$'s exports with its share in world trade. Setting $E_{cp} = 1$ if $\mathrm{RCA}_{cp} \ge 1$ (and 0 otherwise) defines a bipartite country–product network, whose degrees are the **diversification** of a country and the **ubiquity** of a product:

\begin{equation*}
\mathrm{RCA}_{cp} = \frac{x_{cp} \big/ \sum_{p'} x_{cp'}}{\sum_{c'} x_{c'p} \big/ \sum_{c',p'} x_{c'p'}}, \qquad k_{c,0} = \sum_p E_{cp}, \qquad k_{p,0} = \sum_c E_{cp}.
\tag{5.28}
\end{equation*}

Ordered by diversity, the matrix is roughly triangular: diversified countries export almost everything, and poorly diversified countries export mainly products that many others also export. Hidalgo and Hausmann's **method of reflections** iterates averages across the network,

\begin{equation*}
k_{c,N} = \frac{1}{k_{c,0}}\sum_p E_{cp}\,k_{p,N-1}, \qquad k_{p,N} = \frac{1}{k_{p,0}}\sum_c E_{cp}\,k_{c,N-1},
\tag{5.29}
\end{equation*}

so $k_{c,1}$ averages how common a country's export products are, $k_{c,2}$ the mean diversification of countries exporting similar products, and so on (even orders refine diversity, odd orders ubiquity). Diversity and mean ubiquity are negatively correlated: rich countries make many exclusive products, poor countries few common ones. Whether these indicators predict growth is a regression test:

\begin{equation*}
\ln\frac{\mathrm{GDP}_c(t+\Delta t)}{\mathrm{GDP}_c(t)} = a + b_1\,\mathrm{GDP}_c(t) + b_2\,k_{c,N}(t) + b_3\,k_{c,N+1}(t),
\tag{5.30}
\end{equation*}

where GDP is per capita at purchasing-power parity and $a, b_1, b_2, b_3$ are fitted coefficients. The structural indicators measured in the mid-1980s turned out to be significant predictors of growth over the following 5–20 years.

Pietronero and co-workers argued that a product exported also by weakly diversified countries cannot require rare capabilities, however few countries export it, so averaging is the wrong operation. Their **fitness–complexity** iteration is nonlinear:

\begin{equation*}
\tilde F_c^{(n)} = \sum_p E_{cp}\,Q_p^{(n-1)}, \qquad \tilde Q_p^{(n)} = \frac{1}{\sum_c E_{cp}\,/\,F_c^{(n-1)}}, \qquad F_c^{(n)} = \frac{\tilde F_c^{(n)}}{\langle \tilde F^{(n)}\rangle}, \quad Q_p^{(n)} = \frac{\tilde Q_p^{(n)}}{\langle \tilde Q^{(n)}\rangle},
\tag{5.31}
\end{equation*}

starting from $F_c^{(0)} = Q_p^{(0)} = 1$. Country fitness $F_c$ sums the complexities of its products; product complexity $Q_p$ is dominated by the *least* fit exporters, because one weak exporter shows the product is easy. Countries trace paths in the plane of log fitness and log GDP. Above a fitness threshold the paths are orderly ("laminar"): countries drift toward a diagonal band of GDP sustainable by their fitness, some first building fitness and then growing rapidly in income (several Asian economies), others rich from raw materials but with low fitness. Below the threshold the paths are erratic and growth is unpredictable.

The second application models the capabilities themselves with a CCC model, one per country. A fixed matrix $\Pi_{pi} = 1$ if product $p$ requires capability $i$; $\sigma_{ic}(t) = 1$ if country $c$ has capability $i$. A country exports a product when it has all required capabilities, and capabilities follow production and suppression rules:

\begin{equation*}
E_{cp}(t) = \begin{cases} 1 & \text{if } \sum_i \Pi_{pi}\,\sigma_{ic}(t) = \sum_i \Pi_{pi},\\ 0 & \text{otherwise,}\end{cases} \qquad f_{ic}(t) = \sum_{j,k} M^+_{ijk}\,\sigma_{jc}\sigma_{kc} - \sum_{k} M^-_{ik}\,\sigma_{kc},
\tag{5.32}
\end{equation*}

where $M^+$ is a random production table with density $r^+$, and $M^-_{ik} = 1$ means capability $k$ suppresses $i$: whenever $j$ and $k$ produce a capability, with probability $r^-$ the new capability suppresses one of its two precursors (smart factories replace conventional ones). States update by (5.26) with a small rate of spontaneous gains and losses (a firm relocating). All countries share the same rules; they differ only in their initial capabilities, so the model is strongly history dependent. Calibrated with each country's initial product diversity and with model time scaled to the observed rate of product appearances and disappearances, it reproduces the uneven change in export diversity of about a hundred countries over a decade and a half. Weakly diversified countries stay where they are, fully diversified ones too, and the largest gains occur in between, in countries near the creative transition. The interpretation follows Section 5.10: **sub-critical** countries are in a poverty trap, with too few capabilities to start combinatorial growth; **critical** countries sit at the threshold and may or may not take off; **supra-critical** countries maintain their diversity. Because the systems are finite, the threshold is a band, roughly between one and two hundred products in the calibration.

## 5.14 Worked example

**Problem.** A riparian shrub population is described by $N = 10$ binary traits (rooting depth, seed release timing, flood tolerance, and so on), with fitness given by the NK model (5.8). (a) For $K = 0$, how many local optima are there, and how many accepted mutations does an adaptive walk from a random genotype need on average? (b) For $K = N - 1$, what is the expected number of local optima? (c) Check these values by enumerating all $2^{10} = 1024$ genotypes for random landscapes and find how ruggedness changes the walks for intermediate $K$.

**(a) Smooth landscape.** With $K = 0$, gene $i$ contributes $f_i(s_i)$ regardless of the other genes, so the best genotype takes the better allele at each locus. Any other genotype has at least one locus with the worse allele, and flipping it raises $F$, so there is exactly **one** local optimum, which is also global. Every accepted mutation fixes one wrong locus and no accepted mutation breaks a right one, so the walk length equals the Hamming distance to the optimum. From a random start each locus is wrong with probability 1/2, so the mean walk length is $N/2 = 5$.

**(b) Maximally rugged landscape.** With $K = N - 1$ every gene's contribution depends on the whole genotype, so the fitnesses of the 1024 genotypes are independent random numbers. A genotype is a local optimum if it is the fittest of itself and its $N$ neighbors; by symmetry each of these $N + 1$ values has the same chance of being the largest, so the probability is $1/(N+1)$ and the expected count is

\begin{equation*}
\langle n_{\text{opt}}\rangle = \frac{2^N}{N+1} = \frac{1024}{11} \approx 93 .
\end{equation*}

**(c) Enumeration.** The code below builds 30 random landscapes for each $K$, counts genotypes fitter than all ten neighbors, and runs adaptive walks (random fitter neighbor, as with random mutations accepted only if fitter) from seven random starts on each landscape.

```{code-cell} python
:tags: [hide-input]
# NK landscapes with N = 10: number of local optima and adaptive-walk statistics.
rng = np.random.default_rng(7)
N = 10; g = np.arange(2**N); bits = (g[:, None] >> np.arange(N)) & 1; flips = g[:, None] ^ (1 << np.arange(N))
def nk_landscape(K):
    F = np.zeros(2**N)
    for i in range(N):
        nb = np.r_[i, rng.choice(np.delete(np.arange(N), i), K, replace=False)]
        F += rng.random(2**(K + 1))[(bits[:, nb] << np.arange(K + 1)).sum(1)]
    return F / N
def walk(F, s, steps=0):                              # accept a random fitter one-bit mutant until none is left
    while (up := flips[s][F[flips[s]] > F[s]]).size: s = rng.choice(up); steps += 1
    return steps, F[s]
print(" K   local optima   walk length   final fitness   global maximum")
for K in (0, 2, 5, 9):
    n_opt, L, Fend, Fmax = [], [], [], []
    for _ in range(30):
        F = nk_landscape(K); n_opt.append((F[:, None] > F[flips]).all(1).sum()); Fmax.append(F.max())
        for st, fe in (walk(F, s0) for s0 in rng.integers(0, 2**N, 7)): L.append(st); Fend.append(fe)
    print(f"{K:2d}   {np.mean(n_opt):12.1f}   {np.mean(L):11.2f}   {np.mean(Fend):13.3f}   {np.mean(Fmax):14.3f}")
    glue(f"nk_opt{K}", float(np.mean(n_opt)), display=False); glue(f"nk_len{K}", float(np.mean(L)), display=False)
```

The enumeration confirms the hand results: one optimum and mean walks of {glue:text}`nk_len0:.1f` steps for $K = 0$, and {glue:text}`nk_opt9:.1f` optima for $K = 9$, close to the expected 93 (the difference is sampling noise). In between, $K = 2$ gives {glue:text}`nk_opt2:.1f` and $K = 5$ gives {glue:text}`nk_opt5:.1f` optima, and the walks shorten from {glue:text}`nk_len0:.1f` to {glue:text}`nk_len9:.1f` steps. Walks on rugged landscapes stop early on peaks that are lower than the global maximum, which is the trapping behind the frozen regime of the NKCS model. For a shrub population, a richer web of trait interactions means fewer adjustments before it stalls, and more variation among populations stalled on different local peaks.

## 5.15 Key equations

- (5.1), (5.7) Co-evolution of states and interactions; the general evolution algorithm in discrete time.
- (5.2)–(5.6) Replicator equation; replication and competition; Lotka–Volterra; replicator–mutator and quasispecies; catalytic network equation.
- (5.8)–(5.10) NK fitness; Ising energy and Boltzmann weights; NK fitness as a negative spin-glass energy.
- (5.11)–(5.13) Moore's and Wright's laws; one-component learning curve; design-structure exponent.
- (5.14) Bak–Sneppen waiting time and extremal update.
- (5.15)–(5.18) Jain–Krishna dynamics and Perron–Frobenius attractor, cycle theorem, keystone index, competitive variant.
- (5.19) Sequentially linear model with positivity; maximal Lyapunov exponent.
- (5.20)–(5.21) Solé–Manrubia extinction and niche refilling; default cascade in a financial network.
- (5.22)–(5.24) Adjacent possible, combinatorial growth recurrence and cubic mean-field closure.
- (5.25) Number of Boolean functions with $n$ inputs and $m$ outputs.
- (5.26)–(5.27) CCC fitness and update rule; active production network.
- (5.28)–(5.31) Revealed comparative advantage and degrees; method of reflections; growth regression; fitness–complexity iteration.
- (5.32) Multicountry CCC model: exports from capabilities and capability fitness.

## 5.16 Check your understanding

1. In the one-component learning model (5.12) with $y_0 = 1$, what is the expected unit cost after 98 redesign attempts? How many more attempts halve it again?
2. A system has $N = 1000$ possible entities, rule density $r = 3$ and $n_0 = 100$ existing entities. Use (5.22) to estimate how many new entities can appear in the first step. Why does the answer grow faster than linearly in $n_0$?
3. In a Jain–Krishna network, species 1 and 2 catalyze each other, 2 catalyzes 3, and 3 catalyzes 4; no other links exist. What are $\lambda_1$, the autocatalytic set and the keystone indices of species 1 and 4?
4. A country exports goods worth 200 (million US dollars), of which 20 are fresh fruit. World trade totals 20 000, of which fruit is 500. Compute the RCA. Does $E_{cp} = 1$?
5. Why does the Bak–Sneppen model need no tuning to be critical, whereas the NKCS model reaches criticality only at $K_c$?
6. How many Boolean functions with two inputs and one output exist? Explain why the Arthur–Polak model needs intermediate goals to find an eight-bit adder.

```{admonition} Answers
:class: dropdown
1. $y(98) = 1/(1 + 98/2) = 1/50 = 0.02$. Halving to 0.01 requires $1 + n/2 = 100$, i.e., $n = 198$: another 100 attempts. Each halving costs about as many attempts as all previous ones, the signature of a power law with exponent 1.
2. $\Delta n_0 = 3\cdot 100^2/1000 \cdot (1 - 0.1) = 27$. The number of available pairs grows as $n_0^2$, so combinatorial systems accelerate with their own diversity; the factor $1 - n_0/N$ only matters near saturation.
3. The only cycle is 1 ⇄ 2, so $\lambda_1 = 1$ by (5.16). The autocatalytic set is the cycle plus its out-component, {1, 2, 3, 4}. Removing species 1 leaves an acyclic network ($\lambda_1^{(-1)} = 0$), so $K_1 = 1$: a keystone. Removing species 4 leaves the cycle intact, so $K_4 = 0$.
4. $\mathrm{RCA} = (20/200)/(500/20\,000) = 0.10/0.025 = 4$. Since $\mathrm{RCA} \ge 1$, $E_{cp} = 1$.
5. Bak–Sneppen always mutates the least fit species, an extremal rule that keeps pushing the barrier distribution toward the threshold where avalanches are critical; the dynamics itself finds the critical state. In NKCS the ruggedness $K$ is an external parameter: avalanches are finite for $K > K_c$ and unbounded for $K < K_c$, so criticality requires $K$ to be set (or evolved) to $K_c$.
6. By (5.25), $(2^1)^{2^2} = 16$ (including NAND, AND, OR, XOR). The eight-bit adder is one of about $10^{177\,554}$ functions with 16 inputs and 9 outputs, so random wiring essentially never finds it. Keeping two- and four-bit adders as building blocks turns one impossible jump into a chain of short, likely ones.
```

## 5.17 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 5.
- Kauffman, S. A. (1993). *The Origins of Order: Self-Organization and Selection in Evolution*. Oxford University Press.
- Bak, P., and Sneppen, K. (1993). Punctuated equilibrium and criticality in a simple model of evolution. *Physical Review Letters*, 71(24), 4083–4086.
- Jain, S., and Krishna, S. (1998). Autocatalytic sets and the growth of complexity in an evolutionary model. *Physical Review Letters*, 81(25), 5684–5687.
- Hidalgo, C. A., and Hausmann, R. (2009). The building blocks of economic complexity. *Proceedings of the National Academy of Sciences*, 106(26), 10570–10575.
- Tacchella, A., Cristelli, M., Caldarelli, G., Gabrielli, A., and Pietronero, L. (2012). A new metrics for countries' fitness and products' complexity. *Scientific Reports*, 2, 723.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
