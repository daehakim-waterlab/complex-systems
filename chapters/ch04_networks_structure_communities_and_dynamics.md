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

# 4. Networks: Structure, Communities and Dynamics

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 4.
```

```{admonition} Core ideas
:class: tip
1. A network records who interacts with whom, how strongly and in which direction. Mathematically it is a matrix, and matrix algebra (powers, spectra, Laplacians) yields its structural measures.
2. Real networks are understood only against random null models. Erdős–Rényi networks fix just the link density; they have Poisson degrees, low clustering, a percolation transition at mean degree one, and a semicircle spectrum.
3. Complex networks add structure: prescribed degree sequences, small-world shortcuts, hubs grown by preferential attachment, and communities detected by cuts, hierarchical clustering or modularity.
4. Networks can be inferred from data as correlation networks, but every link is a hypothesis test; filtering by multiple-testing control, spanning trees or backbone methods is essential, and correlation is not causation.
5. Processes on networks (diffusion, random walks, contagion, opinion dynamics) define centralities such as PageRank, Katz prestige and eigenvector centrality, and thresholds that depend on degree heterogeneity. When the network itself responds to node states, the dynamics co-evolve.
6. Hypergraphs, power graphs, multiplex and multilayer networks capture interactions of many types; a multilayer view of exposures allows systemic risk to be measured with DebtRank.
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

## 4.1 Why networks

In a gas every molecule interacts with every other in the same way; in complex systems interactions are specific. A farmer trades with some neighbors, a gene regulates a few others, a tributary joins one particular river. Networks are the bookkeeping for such specific interactions, and they matter most where the interactions and the states of the components change each other (Chapter 1).

The field began in 1736 when Euler asked whether one walk could cross each of Königsberg's seven bridges exactly once. Reducing each land area to a point and each bridge to a line, he noted that a walk passing through a point uses an even number of its lines, so at most the two end points may have an odd number; in Königsberg all four had odd numbers (three, three, three and five), so no such walk exists. Graph theory grew slowly from there. In the 1950s Wigner modeled the spectra of heavy nuclei with random matrices, and Erdős and Rényi studied random networks in which every pair is linked with the same probability, finding abrupt transitions in their properties. They already anticipated that realistic networks would need unequal linking probabilities and several types of nodes and links. Two papers in the late 1990s supplied the first such models: Watts and Strogatz explained **small worlds** (strong local clustering yet short distances, echoing Granovetter's "weak ties" and Milgram's letter chains), and Barabási and Albert explained **hubs** and power-law degree distributions by preferential growth. Abundant data and computing then made network analysis a standard tool in biology, economics, finance, public health and data science.

## 4.2 Networks as matrices

A network consists of $N$ **nodes** and $L$ **links** (graph theorists say vertices and edges). An undirected link joins an unordered pair $\{i,j\}$; a directed link $(i,j)$ points from a source $i$ to a target $j$. One undirected link equals a pair of opposite directed links, a perennial source of factors of two. The **adjacency matrix** has $A_{ij} = 1$ if a link exists and 0 otherwise; we follow the convention of storing a directed link from $j$ to $i$ in $A_{ij}$, so that $A$ maps the state of sources to targets. Undirected networks have symmetric $A$. Diagonal entries are **self-loops**; networks without them and with 0/1 entries are **simple**. In a **weighted** network $W_{ij}$ is a real number, possibly negative.

Many systems link two kinds of objects: gauges and storm events, species and habitats, countries and products. In such **bipartite** networks links only join nodes of different types. With $N_1$ nodes of one type and $N_2$ of the other, the $N_1 \times N_2$ **incidence matrix** $B$ has $B_{ij} = 1$ when node $i$ of type one is linked to node $j$ of type two; the adjacency matrix then has the block form shown first in (4.1).

Multipartite networks have the same block form. Bipartite networks also represent **multigraphs** (several links between one pair, as in Königsberg) and **hypergraphs** (links joining more than two nodes): turn every link into a node of a second type. Applied to a simple network with $N \times L$ node–link incidence matrix $B$, this gives the remaining relations:

\begin{equation*}
A = \begin{pmatrix} 0_{N_1\times N_1} & B \\ B^{\mathsf T} & 0_{N_2 \times N_2} \end{pmatrix}, \qquad B B^{\mathsf T} = A + D, \qquad \mathcal{L} = O\,O^{\mathsf T} = D - A, \qquad A' = B^{\mathsf T} B - 2 I
\tag{4.1}
\end{equation*}

where $D$ is the diagonal matrix of degrees, $O$ the oriented incidence matrix ($-1$ at the source and $+1$ at the target of each link, directions assigned arbitrarily for undirected links), $\mathcal{L}$ the **Laplacian** and $A'$ that of the **line graph**, the dual network whose nodes are the original links, connected when they share a node. More generally $BB^{\mathsf T}$ and $B^{\mathsf T}B$ (minus their diagonals) give the two **one-mode projections** of a bipartite network: gauges linked when they recorded a common storm, storms linked when a common gauge recorded them.

## 4.3 Measuring a network

### Degrees and their correlations

The **degree** counts the links of a node. With our convention

\begin{equation*}
k_i = \sum_j A_{ij}, \qquad k_i^{\text{in}} = \sum_j A_{ij}, \qquad k_i^{\text{out}} = \sum_j A_{ji}, \qquad s_i = \sum_j W_{ij}, \qquad \sum_i k_i = 2L, \qquad \rho = \frac{L}{N(N-1)/2}
\tag{4.2}
\end{equation*}

for undirected, in- and out-degree of directed networks, and the **strength** $s_i$ of weighted ones; in a directed network $k_i = k_i^{\text{in}} + k_i^{\text{out}}$. The **handshake lemma** $\sum k_i = 2L$ gives the mean degree $\langle k\rangle = 2L/N$, twice the links-per-node ratio $L/N$. The **density** (connectance) $\rho$ is the fraction of possible links present. A network with all degrees equal is **regular**; with $k = N-1$ it is **complete**. The **degree distribution** $P(k)$, the share of nodes with degree $k$, is usually the first thing to look at.

Do hubs attach to hubs? The **nearest-neighbor degree** $k_i^{nn}$ is the mean degree of $i$'s neighbors, and **assortativity** is a Pearson correlation of degrees: $r = \operatorname{corr}(k_i, k_i^{nn})$ over nodes, or $r = \operatorname{corr}(k_i, k_j)$ over the two ends $\{i,j\}$ of every link. Social networks tend to be assortative ($r > 0$), technological and biological ones disassortative ($r < 0$). The node-based version weights low-degree nodes more, the link-based version weights every link equally.

### Walks, paths and components

A **walk** is a sequence of nodes in which consecutive nodes are linked; its length is the number of steps. A walk that repeats no node is a **path**; one that repeats no link is a **trail**; closed versions are circuits and, without repeated nodes, **cycles**. A **Hamiltonian path** visits every node once; an **Eulerian trail** uses every link once (Euler's question). Matrix powers count walks:

\begin{equation*}
\left(A^{n}\right)_{ij} = \#\{\text{walks with } n \text{ steps from } j \text{ to } i\}, \qquad R = \frac{\operatorname{tr} A^2}{L}
\tag{4.3}
\end{equation*}

because a walk $j \to l \to i$ contributes $A_{il}A_{lj}$ to $(A^2)_{ij}$. Walks may revisit nodes, so $(A^n)_{ij}$ overcounts paths. For a directed network $\operatorname{tr}A^2$ counts mutual pairs, so $R$ is the **reciprocity**, the probability that a link is returned; $R = 1$ means effectively undirected.

A network is **connected** if a path joins every pair. **Components** are maximal connected induced subnetworks (an induced subnetwork keeps all links among a chosen node set, obtained by deleting rows and columns of $A$). Links whose removal increases the number of components are **bridges**; nodes with this property are **cut nodes**. A **tree** is a connected network that contains no cycle, so every link is a bridge; a **forest** is a set of trees; a tree with a designated **root** defines a hierarchy, and nodes of degree one are **leaves**. A river network is a rooted tree with the outlet as root. Fully linked induced subnetworks are **cliques**. Directed networks have a richer **bow-tie** structure: a **strongly connected component** (SCC) in which every node reaches every other, an **in-component** of nodes that can reach the SCC, and an **out-component** reachable from it.

### Distances and centrality

The shortest connection between two nodes, the **geodesic**, has a length $\ell(i,j)$ that serves as a distance, infinite between components. The largest distance is the **diameter**; the average over pairs is the **characteristic distance**. Distances define two classic **centralities**, measures of a node's importance beyond its degree:

\begin{equation*}
C^{\text{c}}_i = \frac{N-1}{\sum_{j\ne i} \ell(i,j)} \quad \text{or} \quad \sum_{j \ne i} \delta^{\,\ell(i,j)}, \qquad\qquad C^{\text{b}}_i = \sum_{j \ne i \ne k} \frac{n_i(j,k)}{n(j,k)}
\tag{4.4}
\end{equation*}

Closeness $C^{\text{c}}$ is the inverse mean distance (the variant with $0 < \delta < 1$ damps the effect of very distant nodes); betweenness $C^{\text{b}}$ sums, over pairs, the share of the $n(j,k)$ shortest paths that pass through $i$. Nodes with high closeness are good spreaders; nodes with high betweenness are bottlenecks between otherwise poorly linked regions, such as a confluence that all routes cross. A third family of centralities comes from random walks (Section 4.8).

### Clustering

The **clustering coefficient** $C_i$ measures how likely two neighbors of node $i$ are to be linked themselves (densely linked groups are called communities instead, Section 4.6). Each linked pair of $i$'s neighbors closes a triangle, counted twice in $(A^3)_{ii}$:

\begin{equation*}
C_i = \frac{(A^3)_{ii}}{k_i(k_i-1)}, \qquad \langle C\rangle = \frac{1}{N}\sum_i C_i, \qquad C = \frac{\sum_i (A^3)_{ii}}{\sum_i k_i(k_i - 1)}
\tag{4.5}
\end{equation*}

for nodes with $k_i > 1$. The average clustering $\langle C\rangle$ weights low-degree nodes more than the **overall clustering** $C$ (closed triads over paths of length two); they coincide only if clustering does not depend on degree. Among three nodes of an undirected network there are four configurations (the **triad motifs**), and clustering compares the closed triangle with the open two-link chain. Directed networks have 16 triad motifs, 13 without isolated nodes, and no unique clustering coefficient; the simplest choice is to symmetrize the network first.

## 4.4 Random networks

Suppose a network of rainfall stations shows average clustering 0.3. Is that remarkable? Only a **null model**, a random network sharing some properties with the observed one, can say. Randomness can enter through each matrix entry (probabilistic), through stochastic addition and removal of nodes and links over time (dynamic), or by drawing the whole matrix from a distribution (static); from realizations alone these cannot be told apart. A "random network" is therefore an **ensemble** of matrices with probabilities, close to random matrix theory.

### Erdős–Rényi networks

In the **Erdős–Rényi (ER)** ensemble every one of the $N(N-1)/2$ pairs is linked independently with probability $p$; in the variant $G(N, L)$ exactly $L$ links are placed uniformly. The probability of a particular network is given by the first expression in (4.6); the two ensembles coincide for large $N$. A node's degree results from $N-1$ coin flips, so it is binomial and, for large $N$, Poisson (hence "Poisson networks"):

\begin{equation*}
\begin{aligned}
P(A) = p^{L} (1-p)^{N(N-1)/2 - L} \quad \text{or} \quad P(A) = \binom{N(N-1)/2}{L}^{-1} \\
P(k) = \binom{N-1}{k} p^{k}(1-p)^{N-1-k} \approx \frac{\langle k\rangle^{k}}{k!}e^{-\langle k\rangle}, \qquad \langle k\rangle = (N-1)p, \qquad \sigma_k^2 = (N-1)p(1-p) \approx \langle k\rangle, \qquad C_i = p
\end{aligned}
\tag{4.6}
\end{equation*}

The second moment is $\langle k^2\rangle = (N-1)(N-2)p^2 + (N-1)p$. Clustering equals $p$ because any two neighbors are linked with that probability, independently of everything else.

### Phase transitions

ER networks change character abruptly as $p$ grows with $N$. A property $X$ has a **threshold function** $t(N)$ if $p(N)/t(N) \to 0$ implies $P(X\mid N) \to 0$ and $p(N)/t(N) \to \infty$ implies $P(X \mid N) \to 1$ as $N \to \infty$. The first link appears at $t = N^{-2}$, the first connected triple at $N^{-3/2}$, cycles and a giant component at $N^{-1}$, and the network becomes connected at $t = \ln N / N$. A **giant component** contains a non-vanishing fraction $q$ of all nodes as $N \to \infty$ (it need not include all of them). A new node avoids it only if all its $k$ neighbors do, so

\begin{equation*}
1 - q = \sum_k (1-q)^{k} P(k) = e^{-\langle k\rangle q}
\tag{4.7}
\end{equation*}

using the Poisson degrees. A non-zero solution exists only for $\langle k\rangle > 1$: the **percolation transition** of random networks (compare lattice percolation in Chapter 3). Figure 4.1b shows how finite networks approach this curve.

### Spectra

The eigenvalues of $A$ form the network's **spectrum**. By the **Perron–Frobenius theorem**, a non-negative matrix that is irreducible (a connected undirected or strongly connected directed network) has a largest eigenvalue that is real and positive, with an eigenvector whose entries are all positive; every other eigenvector has a negative or complex entry. For symmetric $N \times N$ random matrices whose independent entries have zero mean and variance $m^2$, the eigenvalue density converges to **Wigner's semicircle**; for non-symmetric ones the complex eigenvalues fill a disk uniformly (**Girko's circular law**):

\begin{equation*}
\varrho(x) = \frac{\sqrt{4Nm^2 - x^2}}{2\pi N m^2}, \quad |x| \le 2m\sqrt{N}, \qquad\qquad \varrho(z) = \frac{1}{\pi N m^2}, \quad |z| \le m\sqrt{N}
\tag{4.8}
\end{equation*}

ER matrices have mean $p$ rather than zero, so their spectrum splits into a Perron–Frobenius eigenvalue near $\langle k\rangle$ and a bulk centered near $-p$ that follows the semicircle (undirected) or the circular law (directed) with $m^2 = p(1-p)$.

```{code-cell} python
:tags: [hide-input]
# Small network helpers (numpy/scipy only) used throughout this chapter.
from scipy import sparse
from scipy.sparse.csgraph import connected_components
def adjacency(edges, N):                     # symmetric 0/1 matrix; self-loops and multilinks dropped
    e = np.asarray(edges); e = e[e[:, 0] != e[:, 1]]
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)).tocsr()
    return ((A + A.T) > 0).astype(float)
def er_graph(N, p, rng):                     # binomial number of uniformly placed links
    return adjacency(rng.integers(0, N, (rng.binomial(N * (N - 1) // 2, p), 2)), N)
def ba_graph(N, m, rng):                     # each new node links to m distinct nodes, chosen proportionally to degree
    edges = [(i, j) for i in range(m + 1) for j in range(i)]
    ends = [v for e in edges for v in e]    # each node appears once per link end
    for new in range(m + 1, N):
        chosen = set()
        while len(chosen) < m:
            chosen.add(ends[rng.integers(len(ends))])
        edges += [(new, t) for t in chosen]; ends += [v for t in chosen for v in (new, t)]
    return adjacency(edges, N)
def giant_fraction(A):
    return np.bincount(connected_components(A, directed=False)[1]).max() / A.shape[0]
```

```{code-cell} python
:tags: [hide-input]
# Erdos-Renyi networks: (a) adjacency spectrum, (b) giant component versus mean degree.
rng = np.random.default_rng(1)
N, p = 1000, 0.05
ev = np.linalg.eigvalsh(er_graph(N, p, rng).toarray())
glue("er_pf", float(ev[-1]), display=False); glue("er_kmean", float((N - 1) * p), display=False)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
axa.hist(ev[:-1], bins=50, density=True, color=c1, alpha=0.6, label="bulk eigenvalues")
R = 2 * np.sqrt(N * p * (1 - p)); x = np.linspace(-R, R, 300)
axa.plot(x - p, np.sqrt(R**2 - x**2) * 2 / (np.pi * R**2), color=ink, lw=1.3, label="semicircle (4.8)")
axa.text(0.98, 0.97, f"largest eigenvalue {ev[-1]:.1f}\n(off scale, near mean degree)", transform=axa.transAxes,
         ha="right", va="top", color=c2, fontsize=9)
axa.set(xlabel="Eigenvalue", ylabel="Density", ylim=(0, 0.07), title=f"(a) Spectrum, N = {N}, p = {p}"); axa.legend(fontsize=9, loc="upper left")
ks = np.linspace(0, 4, 33)
for N, col in ((100, c3), (1000, c1), (10000, c2)):
    axb.plot(ks, [np.mean([giant_fraction(er_graph(N, k / (N - 1), rng)) for _ in range(5)]) for k in ks],
             "o", ms=3, color=col, label=f"N = {N}")
q = np.ones_like(ks)
for _ in range(500): q = 1 - np.exp(-ks * q)                # fixed point of Equation (4.7)
axb.plot(ks, q, color=ink, lw=1.3, label=r"theory, $N\to\infty$")
glue("er_q2", float(np.interp(2.0, ks, q)), display=False)
axb.set(xlabel=r"Mean degree $\langle k\rangle$", ylabel="Largest component / N", title="(b) Percolation transition"); axb.legend(fontsize=9)
plt.show()
```

*Figure 4.1. Erdős–Rényi networks. (a) Eigenvalues of one network with $N = 1000$ and $p = 0.05$: the bulk follows Wigner's semicircle shifted to $-p$, and a single eigenvalue, {glue:text}`er_pf:.1f`, sits apart near the mean degree {glue:text}`er_kmean:.1f` (outside the axis range). (b) Fraction of nodes in the largest component. Below $\langle k\rangle = 1$ components are small; above it a giant component emerges, and the simulations approach the solution of (4.7) as $N$ grows; for $\langle k\rangle = 2$ it holds {glue:text}`er_q2:.2f` of all nodes.*

## 4.5 Complex networks

ER networks are maximum-ignorance null models that know only $N$ and $L$. Real networks have skewed degrees, high clustering, short paths or degree correlations, and these features carry information about how they formed. No single statistic captures this variety, so one either compiles a fingerprint of measures or models the formation process directly.

### Prescribed degrees

The **configuration model** is the maximally random network with a given degree sequence $\{k_1,\dots,k_N\}$ (or one drawn from $P(k)$). Give node $i$ exactly $k_i$ link ends ("stubs"), $2L$ in total, and join randomly chosen pairs of stubs until none is left. The result may contain self-loops and multilinks; they are negligible for large sparse networks and can otherwise be removed by degree-preserving rewiring (cut two offending links and reconnect their ends crosswise). Repeated rewiring of an observed network, for instance by double link swaps that keep every degree, erases all structure not implied by the degrees and serves as a null model for clustering, centralities or assortativity.

Following a random link leads to a node of degree $k$ with probability proportional to $k$, because such a node owns $k$ of the $2L$ stubs. Hence the **friendship paradox**: your friends have, on average, more friends than you,

\begin{equation*}
p_{nn}(k) = \frac{k\,P(k)}{\langle k\rangle}, \qquad \langle k_{nn}\rangle = \frac{\langle k^2\rangle}{\langle k\rangle} = \langle k\rangle + \frac{\sigma_k^2}{\langle k\rangle} \ \ge\ \langle k\rangle
\tag{4.9}
\end{equation*}

with equality only for regular networks. (For geometric means the paradox disappears; it is a statement about arithmetic averages.) The **superposition model** reaches arbitrary degree distributions differently: each link is placed with a linking probability drawn from a distribution $Q(p)$, so the network is a mixture of ER networks, an idea borrowed from superstatistics: $P_{\text{super}}(k) = \int_0^1 Q(p)\, \mathrm{Pois}\big(k; (N-1)p\big)\, dp$. A power-law $Q$ gives a power-law $P_{\text{super}}$. In both models everything except the degrees is maximally random, so clustering, centrality and neighbor degrees depend only on a node's own degree.

### Small worlds

Social networks combine strong local clustering with short distances; Milgram's letter chains and later e-mail and messaging studies found typical chain lengths of about six. Watts and Strogatz started from a ring on which each node links to its $K$ nearest nodes ($K/2$ on each side) and rewired each link with probability $\epsilon$ to a random target. The two limits are

\begin{equation*}
\epsilon = 0: \ \ C = \frac{3(K-2)}{4(K-1)}, \ \ \bar\ell \approx \frac{N}{2K}; \qquad\qquad \epsilon = 1: \ \ C \approx \frac{K}{N}, \ \ \bar\ell \approx \frac{\ln N}{\ln K}
\tag{4.10}
\end{equation*}

A few random shortcuts already collapse the characteristic distance $\bar\ell$ to near its random value, while clustering drops only when most links have been rewired. Over a wide range of $\epsilon$ the network is a **small world**. The mechanism is general: one link between two cliques reduces every cross distance from infinity to at most three, which is the role Granovetter assigned to weak ties.

### Hubs and power-law degrees

Many networks contain **hubs** with degrees orders of magnitude above the mean. **Scale-free** networks have power-law degree distributions,

\begin{equation*}
P(k) = \frac{k^{-\gamma}}{Z}, \quad Z = \sum_k k^{-\gamma}, \qquad \frac{P(\lambda k_1)}{P(\lambda k_2)} = \frac{P(k_1)}{P(k_2)} \ \ \text{for all } \lambda > 0
\tag{4.11}
\end{equation*}

so ratios of probabilities are unchanged when all degrees are rescaled (Equation (3.1)); they appear as straight lines on log-log plots, unlike Poisson or exponential laws, and their exponents should be fitted by maximum likelihood (Chapter 3). Barabási and Albert's model (BA) grows them by **preferential attachment**: starting from $m_0$ linked nodes, each new node brings $m \le m_0$ links and attaches to existing node $j$ with probability

\begin{equation*}
\Pi_j = \frac{k_j}{\sum_l k_l}, \qquad P(k) = \frac{2m(m+1)}{k(k+1)(k+2)} \propto k^{-3}, \qquad d \sim \frac{\ln N}{\ln \ln N}, \qquad C \sim N^{-3/4}
\tag{4.12}
\end{equation*}

The exponent $\gamma = 3$ was derived in Chapter 3; an attachment kernel $k + k_0$ gives $\gamma = 3 + k_0/m$, while non-linear kernels $k^{a}$ with $a \ne 1$ destroy the power law. BA networks have diameters $d$ only slightly smaller than ER networks and clustering $C$ that vanishes for large $N$ independently of degree. Preferential attachment needs global knowledge of all degrees, but hubs also arise from local rules in networks that do not grow. The Davidsen–Ebel–Bornholdt model lets a random node introduce two of its neighbors to each other (**triadic closure**; nodes with many neighbors are more often someone's neighbor, an indirect preferential attachment), and with probability $r$ a randomly chosen node dies and a newcomer carrying a single link takes its place. Balancing one added link per step against the $\langle k\rangle - 1$ links lost per replacement gives $1 = r(\langle k\rangle - 1)$, so $\langle k\rangle = 1 + 1/r$, and as $r$ decreases the degrees become power-law distributed while clustering stays high. Merging linked nodes, with random new nodes replacing the merged ones, produces q-exponential degree distributions.

## 4.6 Communities

A **community** is a group of nodes more densely linked among themselves than to the rest, a "noisy component". It describes the mesoscopic level between single nodes and the whole network. Community detection has no unique answer, but several methods are useful.

**Graph partitioning** seeks the **minimum cut**: two disjoint groups of prescribed sizes with the fewest links between them (without fixed sizes the best cut would isolate a low-degree node). Exhaustive search is feasible only for small networks; **spectral bisection** uses the Laplacian instead:

\begin{equation*}
\mathcal{L} = D - A, \qquad \mathcal{L}\mathbf{1} = 0, \qquad \mathbf{x}^{\mathsf T}\mathcal{L}\,\mathbf{x} = \sum_{\{i,j\}} (x_i - x_j)^2 \ \ge 0, \qquad 0 = \mu_1 \le \mu_2 \le \dots \le \mu_N
\tag{4.13}
\end{equation*}

The sum runs over links, so all eigenvalues are non-negative and the all-ones vector has eigenvalue zero. A network with two components has a twice-degenerate zero eigenvalue, with eigenvectors indicating each component. If a few links join the two groups, the second smallest eigenvalue $\mu_2$, the **algebraic connectivity**, becomes slightly positive, and the signs of its eigenvector (the Fiedler vector, orthogonal to $\mathbf 1$) split the nodes into the two groups; the smaller $\mu_2$, the cleaner the cut.

**Hierarchical clustering** does not need the number of groups. It starts from a node similarity computed from rows $\mathbf a_i$ of $A$ and a **linkage** rule for groups $\mathcal A$ and $\mathcal B$:

\begin{equation*}
s_{ij} = \frac{\mathbf a_i\cdot\mathbf a_j}{|\mathbf a_i||\mathbf a_j|} \ \ \text{or} \ \ \frac{|\mathcal N(i)\cap\mathcal N(j)|}{|\mathcal N(i)\cup\mathcal N(j)|}, \qquad S_{\mathcal{AB}} = \max_{i\in\mathcal A, j \in \mathcal B} s_{ij}, \ \ \min_{i,j} s_{ij} \ \ \text{or} \ \ \frac{\sum_{i,j} s_{ij}}{|\mathcal A||\mathcal B|}
\tag{4.14}
\end{equation*}

(cosine or Jaccard similarity, with $\mathcal N(i)$ the neighbors of $i$; Pearson correlation of rows or the number of agreeing entries, $N$ minus the Hamming distance, also serve). The linkages are **single**, **complete** and **average** linkage. Note that two nodes can be similar without being linked. Agglomerative clustering starts with singletons and repeatedly merges the most similar pair of groups; divisive clustering splits from the top. Each step is a level of the resulting dendrogram.

The **Girvan–Newman algorithm** is divisive. Links between communities carry many shortest paths, so it repeatedly deletes the link of largest **edge betweenness** $C^{\text{e}}(l) = \sum_{i \ne j} g_{ij}(l)/g_{ij}$, where $g_{ij}$ is the number of shortest paths between $i$ and $j$ and $g_{ij}(l)$ the number passing through link $l$, recomputing after each removal; every split into more components defines a level.

**Modularity** compares the links inside communities with those expected in a null model, usually the configuration model in which $i$ and $j$ are linked with probability $k_ik_j/2L$:

\begin{equation*}
Q = \frac{1}{2L}\sum_{i,j}\left(A_{ij} - \frac{k_ik_j}{2L}\right)\delta(c_i, c_j) = \frac{1}{4L}\,\mathbf s^{\mathsf T} M \mathbf s, \qquad M_{ij} = A_{ij} - \frac{k_ik_j}{2L}
\tag{4.15}
\end{equation*}

where $c_i$ labels the community of $i$ and $\delta$ is the Kronecker delta. The second form holds for two communities coded by $s_i = \pm 1$, using $\delta(c_i,c_j) = (s_is_j + 1)/2$ and zero row sums of the **modularity matrix** $M$. $Q > 0$ means more internal links than chance. Maximizing $Q$ is NP-hard, so heuristics are used: greedy agglomeration that always merges the pair of communities with the largest gain in $Q$; the **Louvain method**, which moves each node to the neighboring community with the best gain, condenses communities into super-nodes and repeats; **extremal optimization**, which moves the node with the lowest contribution to $Q$; and **spectral methods**, which split by the signs of the leading eigenvector of $M$ (as with the Fiedler vector of $\mathcal L$) and keep splitting while $Q$ increases. Different methods agree on clear structure; checking results visually and across several algorithms is good practice, and no algorithm is best for all problems.

## 4.7 Networks from data: correlation networks

Often interactions are not observed directly, but $T$ observations of $N$ variables are: daily rainfall at $N$ gauges, expression of $N$ genes, prices of $N$ stocks. A **correlation network** links variables whose observations co-vary. Each potential link is a test of the null hypothesis that two variables are independent, giving $N(N-1)/2$ tests at once, and a significant link only shows that some process affects both, perhaps a third, unobserved variable. We assume $T \gg N$.

### Testing one pair

For **binary** observations $x_t, y_t \in \{0, 1\}$, count the joint outcomes $n_{ab}$ ($a, b \in \{0,1\}$) in a 2 × 2 contingency table. Under independence the expected counts are products of the margins, and

\begin{equation*}
\hat n_{ab} = \frac{n(x = a)\, n(y = b)}{T}, \qquad \chi^2 = \sum_{a,b} \frac{(n_{ab} - \hat n_{ab})^2}{\hat n_{ab}}, \qquad p = \int_{\chi^2}^{\infty} f_{\chi^2}(u; 1)\, du
\tag{4.16}
\end{equation*}

follows a chi-squared law with one degree of freedom; small counts call for the Yates correction, which subtracts 0.5 from each $|n_{ab} - \hat n_{ab}|$. For **continuous** observations, Pearson's coefficient equals the cosine of the angle formed by the centered data vectors, and its significance follows from a Student-t statistic with $T-2$ degrees of freedom:

\begin{equation*}
\rho = \frac{\sum_t (x_t - \bar x)(y_t - \bar y)}{\sqrt{\sum_t (x_t - \bar x)^2 \sum_t (y_t - \bar y)^2}}, \qquad t_s = \rho\,\sqrt{\frac{T-2}{1-\rho^2}}
\tag{4.17}
\end{equation*}

A single outlier can create a large $\rho$, so Spearman's rank correlation (Pearson applied to ranks) is a useful companion; requiring both to be significant is a sound rule. For a **continuous and a binary** variable (rain amount on days with and without a frontal passage, say), compare the two groups of $x$ values with a t-test or, for non-normal data, Wilcoxon's rank-sum (Mann–Whitney) test:

\begin{equation*}
\begin{aligned}
t = \frac{\bar x_1 - \bar x_2}{\sigma_p\sqrt{1/n_1 + 1/n_2}}, \ \ \sigma_p^2 = \frac{(n_1-1)\sigma_1^2 + (n_2-1)\sigma_2^2}{T-2} \\
U_g = R_g - \frac{n_g(n_g+1)}{2}, \ \ \langle U\rangle = \frac{n_1n_2}{2}, \ \ \sigma_U = \sqrt{\frac{n_1n_2(n_1+n_2+1)}{12}} \\
JB = \frac{T}{6}\left[S^2 + \frac{(K-3)^2}{4}\right]
\end{aligned}
\tag{4.18}
\end{equation*}

where $n_g$, $\bar x_g$ and $\sigma_g$ are size, mean and standard deviation of group $g$, $R_g$ its rank sum, and $U = \min(U_1, U_2)$ is approximately normal for large samples. Normality itself is checked with the Jarque–Bera statistic, built from skewness $S$ and kurtosis $K$ (3 for a Gaussian) and chi-squared distributed with two degrees of freedom under normality (second line of (4.18)).

### Filtering the network

With $m = N(N-1)/2$ tests at level $p = 0.05$, about $0.05\,m$ links are false positives: 25,000 for 1000 nodes. **Global thresholding** keeps links with $|\rho_{ij}| > \rho_c$, with $\rho_c$ chosen arbitrarily (for instance to keep the mean degree near one for plotting). **Multiple-testing corrections** give the threshold a meaning:

\begin{equation*}
\text{Bonferroni: reject if } p_{ij} \le \frac{\alpha}{m}; \qquad \text{Benjamini–Hochberg: reject the } r^{*} \text{ smallest, } r^{*} = \max\left\{ r : p_{(r)} \le \frac{r\,Q}{m} \right\}
\tag{4.19}
\end{equation*}

Bonferroni controls the **family-wise error rate** $\alpha$, the probability of even one false link, and becomes very strict as $m$ grows like $N^2$. Benjamini–Hochberg controls the **false discovery rate** $Q$, the expected share of false links among those kept ($p_{(r)}$ is the $r$-th smallest p-value); it assumes independent (or positively dependent) tests. Control the FWER when every false link is costly, the FDR in exploratory work where missing a link is worse; whichever is chosen, use it consistently throughout an analysis.

Thresholds can shatter a network or keep everything attached to a few hubs. The **maximum spanning tree** (MST) keeps the $N-1$ strongest links that connect all nodes without cycles. Kruskal's algorithm builds it by going through links from strongest to weakest and accepting a link whenever it attaches a new node or joins two separate trees. The MST spans the network by construction, but its links need not be significant, so it is often combined with a threshold (MST plus all significant links). **Backboning** methods such as the **disparity filter** test each link against a null model local to each node: the $k_i$ normalized weights $w_{ij} = \rho_{ij}/s_i$ are compared with random splits of the unit interval by $k_i - 1$ uniform points, and $p_{ij} = (1 - w_{ij})^{k_i - 1}$ gives the chance that a random split yields a share at least as large; the link is kept if $p_{ij}$ is below the chosen level. This handles hubs and node strengths that vary over orders of magnitude.

## 4.8 Processes on and of networks

In co-evolving systems (Chapter 1) node states $\sigma_i$ and interactions $M^{\alpha}_{ij}$ of several types $\alpha$ update each other,

\begin{equation*}
\frac{d}{dt}\sigma_i \sim F\!\left(M^{\alpha}_{ij}(t),\, \sigma_j(t)\right), \qquad \frac{d}{dt}M^{\alpha}_{ij} \sim G\!\left(M^{\alpha}_{ij}(t),\, \sigma_j(t)\right)
\tag{4.20}
\end{equation*}

where $d/dt$ means "change over time", not necessarily a derivative. Fixing $M$ gives dynamics **on** networks; letting it change gives dynamics **of** networks.

### Random walks and centrality

Let $x_i(t)$ count the walkers sitting on node $i$. In a general walker model each walker at $j$ is replaced by $n(j \to i)$ walkers at $i$ in the next step, and $\beta_i$ new walkers are born at $i$:

\begin{equation*}
x_i(t+1) = \sum_j n(j \to i)\, x_j(t) + \beta_i
\tag{4.21}
\end{equation*}

The stationary distribution $x^*$ ranks nodes, and choices of $n$ and $\beta$ give different centralities. With $n(j\to i) = A_{ij}$, $\beta = 0$ and one walker per node, one step gives the degree; iterating ranks a node by the centrality of its neighbors, recursively. In the **conservative random walk**, each walker moves to a random neighbor, $n(j\to i) = A_{ij}/k_j$; on a weighted directed network the out-strength replaces $k_j$. A different notion of diffusion is physical transport by **Fick's law**, a flux proportional to the difference in concentration between linked nodes, $dx_i/dt = D_{\text{diff}}\sum_j A_{ij}(x_j - x_i)$:

\begin{equation*}
\mathbf x(t+1) = A D^{-1}\mathbf x(t), \ \ \mathbf x^* \propto \mathbf k; \qquad \frac{d\mathbf x}{dt} = -D_{\text{diff}}\,\mathcal{L}\,\mathbf x, \ \ \mathbf x(t) = \sum_i c_i(0)\, e^{-D_{\text{diff}}\mu_i t}\,\mathbf v_i \ \to\ c_1(0)\,\mathbf 1
\tag{4.22}
\end{equation*}

where $\mathbf k$ is the degree vector, $\mathbf v_i$ are the eigenvectors of $\mathcal L$ with eigenvalues $\mu_i$ (4.13) and $D_{\text{diff}}$ is the diffusion constant. The random walk visits nodes in proportion to their degree on an undirected connected network, while Laplacian transport spreads the substance evenly (on each component, if the zero eigenvalue is degenerate). The two are related through the **random-walk Laplacian** $\mathcal L D^{-1} = I - AD^{-1}$; the decay rates $\mu_i$ are the network analog of diffusion modes in a heated bar.

If walkers are copied along every link, $n(j\to i) = A_{ij}$, the population grows by the largest eigenvalue $\lambda_1$ per step and its shape converges to the Perron–Frobenius eigenvector, the **eigenvector centrality**, $A\mathbf x^* = \lambda_1\mathbf x^*$ (first relation in (4.23)). Its entries are positive, and the growth factor can be normalized away. On directed networks, however, nodes without incoming links lose their walkers after one step, so the whole in-component gets zero centrality. A constant birth rate repairs this (**Katz prestige**); splitting a node's walkers among its out-links instead of copying them, as a web surfer clicks only one link, gives **PageRank**:

\begin{equation*}
A\,\mathbf x^* = \lambda_1 \mathbf x^*, \qquad \mathbf x^* = \beta\left(I - \alpha A\right)^{-1}\mathbf 1, \quad 0 < \alpha < \frac{1}{\lambda_1}; \qquad\qquad \mathbf x^* = \beta\left(I - \alpha A D_{\text{out}}^{-1}\right)^{-1}\mathbf 1, \quad \alpha \approx 0.85
\tag{4.23}
\end{equation*}

where $\beta$ can be set to one, $\alpha$ keeps the population finite, and $D_{\text{out}}$ is diagonal with entries $\max(k_j^{\text{out}}, 1)$. Without births and with $\alpha = 1$, PageRank reduces to the conservative random walk (4.22). On a river network, with each link pointing downstream, $A$ is nilpotent ($\lambda_1 = 0$), eigenvector centrality is zero everywhere, and Katz prestige with $\alpha = 1$ counts the upstream nodes of every reach, a discrete contributing area.

### Epidemics and thresholds

In contagion models only some nodes accept walkers. In the **SI model** nodes are susceptible or infected, and infection passes along every link, so on an ER network an outbreak started in the giant component reaches all of it and the infected fraction is $q$ of (4.7). If a fraction $\pi$ of nodes is immunized at random, the disease spreads on the ER subnetwork of the $(1-\pi)N$ susceptible nodes, which percolates only if its mean degree exceeds one: $\pi_c = 1 - 1/(Np)$, and the infected share of susceptible nodes solves $q = 1 - e^{-(1-\pi)Np\,q}$. In the **SIS model** infected nodes infect each susceptible neighbor at rate $\eta$ and recover at rate $\delta$; set $\delta = 1$ so that the spreading rate is $\lambda = \eta/\delta$. On homogeneous networks (ER, small worlds) an infected node infects about $R_0 = \lambda\langle k\rangle$ others, giving a threshold $\lambda_c = 1/\langle k\rangle$, and the prevalence grows roughly in proportion to $\lambda - \lambda_c$ above it. With heterogeneous degrees, the node reached by an infection has on average $\langle k^2\rangle/\langle k\rangle$ links by (4.9), one of which leads back to its infector, so

\begin{equation*}
R' = \lambda\left(\frac{\langle k^2\rangle}{\langle k\rangle} - 1\right), \qquad \lambda_c = \frac{\langle k\rangle}{\langle k^2\rangle - \langle k\rangle}, \qquad q_{\text{BA}} \approx 2\exp\!\left[-\frac{1}{m\lambda(1-\pi)}\right]
\tag{4.24}
\end{equation*}

For scale-free networks with $\gamma \le 3$, $\langle k^2\rangle$ diverges with $N$ while $\langle k\rangle$ stays finite, so $\lambda_c \to 0$: **there is no epidemic threshold**. Figure 4.2 shows how strongly hubs lower the threshold. Random immunization only rescales $\lambda$ to $\lambda(1-\pi)$, and on BA networks (with $m$ links per new node) the prevalence $q_{\text{BA}}$ stays positive unless everyone is immunized; targeting hubs works far better. The **SIR model** adds a removed (recovered or dead) state, and SIRS models let immunity fade. Without network structure (everyone meets everyone), SIR reduces to the classic mean-field equations for the fractions $S$, $I$ and $R$:

\begin{equation*}
\frac{dS}{dt} = -\eta\, S I, \qquad \frac{dI}{dt} = \eta\, S I - \delta I, \qquad \frac{dR}{dt} = \delta I, \qquad S + I + R = 1
\tag{4.25}
\end{equation*}

```{code-cell} python
:tags: [hide-input]
# (a) Degree distributions of BA and ER networks with the same mean degree; (b) SIS prevalence on both.
rng = np.random.default_rng(5)
N, dt, lams = 3000, 0.2, np.linspace(0.02, 0.6, 30)
nets = {"BA (m = 2)": (ba_graph(N, 2, rng), c2), "ER": (er_graph(N, 4 / (N - 1), rng), c1)}
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9))
for name, (A, col) in nets.items():
    k = np.asarray(A.sum(axis=1)).ravel()
    lam_c = k.mean() / ((k**2).mean() - k.mean())                         # Equation (4.24)
    glue(f"lamc_{name[:2]}", float(lam_c), display=False); glue(f"kmax_{name[:2]}", float(k.max()), display=False)
    ks = np.sort(k)[::-1]
    axa.loglog(ks, np.arange(1, N + 1) / N, color=col, lw=1.5, label=f"{name}, " + r"$\langle k\rangle$" + f" = {k.mean():.1f}")
    X, prev = rng.random((N, lams.size)) < 0.2, np.zeros(lams.size)      # infected nodes, one column per lambda
    for t in range(1000):
        p_inf = 1 - (1 - lams * dt) ** (A @ X.astype(float))              # at least one infected neighbor transmits
        X = (X | (rng.random(X.shape) < p_inf)) & ~(X & (rng.random(X.shape) < dt))
        prev += X.mean(axis=0) * (t >= 600) / 400
    axb.plot(lams, prev, "o-", ms=3, color=col, label=name)
    axb.axvline(lam_c, color=col, ls="--", lw=1)
axa.loglog(kk := np.array([4, 100]), (kk / 2.0) ** -2.0, ":", color=ink2, label=r"$k^{-2}$ (density $k^{-3}$)")
axa.set(xlabel="Degree k", ylabel="P(K ≥ k)", title="(a) Degree distributions"); axa.legend(fontsize=9)
axb.set(xlabel=r"Spreading rate $\lambda = \eta/\delta$", ylabel="Infected fraction", title="(b) SIS prevalence"); axb.legend(fontsize=9)
plt.show()
```

*Figure 4.2. Hubs and spreading. (a) Complementary degree distributions of a BA network and an ER network with $N = 3000$ and mean degree 4. The BA network has a power-law tail and a largest degree of {glue:text}`kmax_BA:.0f`, against {glue:text}`kmax_ER:.0f` in the ER network. (b) Stationary prevalence of SIS dynamics (discrete time step 0.2, recovery rate 1). Dashed lines are the thresholds of (4.24): {glue:text}`lamc_ER:.2f` for ER and {glue:text}`lamc_BA:.2f` for BA. Hubs sustain the infection at spreading rates where it dies out on the homogeneous network, and the BA threshold keeps falling as $N$ grows.*

### Adaptive networks and opinion dynamics

If susceptible nodes cut links to infected neighbors and rewire to other susceptible nodes, the network **co-evolves** with the epidemic. Such adaptive SIS models are well described by a few differential equations for node and link densities and show phases absent on static networks: between the healthy and the endemic phase a **bistable** region appears where both are stable, and sometimes **oscillations**. Rewiring isolates infected nodes, which lowers prevalence, but it also packs susceptible nodes densely together, which pushes them toward their epidemic threshold; when that subnetwork is crossed the infection flares up, dissolves the dense cluster, and isolation takes over again. Early in an outbreak avoidance helps, but once an outbreak happens the dense susceptible cluster makes control harder.

Models of competing contagions borrow from spin physics ("sociophysics"): opinions are spins, and agreeing or disagreeing neighbors interact ferromagnetically or antiferromagnetically. They are too simple to calibrate in detail, but they show which micro-rules are compatible with observed collective behavior. In the **voter model**, each node holds $\sigma_i = \pm 1$; a random node copies the opinion of a random neighbor. Activity is measured by the **interface density**, the fraction of links joining disagreeing nodes: $\rho_{\text{IF}} = (4L)^{-1}\sum_{i,j} A_{ij}(1 - \sigma_i\sigma_j)$. It starts near 1/2 for random opinions and reaches 0 at **consensus**, the absorbing state that every finite connected network eventually reaches (each component separately). On infinite small-world networks, and on infinite lattices with $d > 2$, ordering instead stops part-way in long-lived metastable states. Variants include the **majority rule** (always adopt the neighborhood majority), **contrarians** who oppose the majority, and **threshold models** in which a node switches only if a large enough share of neighbors disagrees; the last two can prevent consensus even in finite systems. In the **co-evolving voter model**, the chosen node, if it disagrees with its neighbor, cuts that link with probability $p$ and rewires to a random node of its own opinion, and otherwise copies the neighbor. For $p = 0$ the population reaches a single consensus; for $p = 1$ it splits into two disconnected camps. Between them lies a **fragmentation transition** at a critical $p_c$, near which the time to consensus diverges as a power law. Collective outcomes depend on getting the interaction topology, and its feedback, right.

## 4.9 Beyond simple networks

Most real systems involve several types of interaction among several kinds of nodes. Four generalizations cover most cases.

- **Hypergraphs** allow links (hyperedges) to join any subset of nodes; the possible hyperedges are the $2^N$ elements of the power set $\mathcal P(\mathcal N)$. A column of the incidence matrix lists the nodes of one hyperedge, and the bipartite form of Section 4.2 applies. Co-authorship and joint interactions in machine learning are typical uses.
- **Power graphs** link sets to sets. A chemical reaction such as $2\mathrm{H_2} + \mathrm{O_2} \to 2\mathrm{H_2O}$ maps the set of reactants to the set of products; the adjacency tensor $A_{i_1\dots i_n}^{\,j_1\dots j_m}$ has up to $2^N \times 2^N$ entries, so in practice one uses a directed bipartite network with one node per reaction. Combinatorial evolution (Chapter 5) uses this form.
- **Multiplex networks** have one node set and several link types or layers $\alpha$ (friendship, work and family ties; road, rail and river transport), with links only inside layers. They are described by an adjacency tensor $M^{\alpha}_{ij}$, and scalar measures become vectors, e.g. the degree vector of node $i$.
- **Multilayer networks** are the general case: nodes may live in some layers only, links may join node $i$ in layer $\alpha$ to node $j$ in layer $\beta$, and a sequence of layer sets can index time: $M^{\alpha\beta}_{ij}(t)$ with $t = 1, \dots, T$; multiplex degree vectors read $\mathbf k_i = (k_i^{1}, \dots, k_i^{|\mathcal A|})$.

When every node appears in every layer the structure is called **node-aligned**, and **layer-disjoint** when each node lives in a single layer; it is **diagonal** if inter-layer links only join copies of the same node, **layer-coupled** if those couplings are equal for all nodes, and **categorical** if every copy links to all its other copies. In this language a multiplex is both node-aligned and layer-coupled; a hypergraph corresponds to giving each hyperedge its own layer, in which its members form a clique, with categorical couplings; and directed links between layers recover power graphs. A time-varying simple network is a static multiplex with one layer per time step.

## 4.10 Systemic risk in exposure networks

Lending creates three kinds of risk: **economic risk** (an investment fails), **credit risk** (a borrower does not repay), and **systemic risk**, the risk that defaults cascade until a large part of the system stops functioning. Credit risk travels toward lenders; systemic risk travels the other way, toward borrowers. Borrowing from an isolated wealthy lender carries none; borrowing from a densely connected bank imports some, since my default could start a cascade through it. Regulation that asks each lender for a capital buffer addresses credit risk but not the network. The financial system is a multiplex exposure network $M^{\alpha}_{ij}(t)$ that changes over time, with one layer per contract type (loans, derivatives, securities, foreign exchange).

A systemic-risk centrality should give the share of total economic value lost if a node fails, account for capital, and let each node fail only once; PageRank and Katz prestige do neither of the last two. **DebtRank** does. With $M_{ij}$ the loan from $j$ to $i$ (lost by $j$ if $i$ defaults) and $C_j$ the capital of $j$,

\begin{equation*}
W_{ij} = \min\!\left[1, \frac{M_{ij}}{C_j}\right], \quad v_i = \frac{\sum_j M_{ji}}{\sum_{k,j} M_{jk}}, \quad h_j(t) = \min\!\left[1,\ h_j(t-1) + \sum_{i:\, s_i(t-1) = D} W_{ij}\, h_i(t-1)\right]
\tag{4.26}
\end{equation*}

where $W_{ij}$ is the impact of $i$ on $j$, $v_i$ the relative economic value of $i$, and $h_j \in [0,1]$ the distress of $j$. Each node is undistressed (U), distressed (D) or inactive (I): nodes in the initial set $S$ start distressed with $h = \psi$ ($\psi = 1$ is default), a node becomes D when $h > 0$, and a node that was D becomes I in the next step, so distress propagates only once from each node. The DebtRank of $S$ is the value-weighted distress at the end, excluding the initial shock; weighting by default probabilities $p_i$ over all sets of failing banks gives the **expected systemic loss**:

\begin{equation*}
R_S = \sum_j h_j(T)\,v_j - \sum_j h_j(1)\,v_j, \qquad EL^{\text{syst}} = V\sum_{S\in\mathcal P(\mathcal B)}\ \prod_{i\in S}p_i\prod_{j\notin S}(1-p_j)\, R_S \ \approx\ V\sum_i p_i R_i
\tag{4.27}
\end{equation*}

where $V$ is the total economic value and $\mathcal B$ the set of banks; the approximation $R_S \approx \sum_{i\in S} R_i$ holds when default probabilities or interconnectedness are low. The ordinary expected credit loss of bank $i$ is $\sum_j p_j\,\mathrm{LGD}_j E_{ij}$, with $E_{ij}$ its exposure to $j$ and $\mathrm{LGD}_j$ the share lost given default. Adding one transaction to the network changes both quantities; when its marginal systemic loss exceeds its marginal credit loss, third parties (eventually taxpayers) bear the difference, a classic externality. DebtRank computed on all layers together exceeds the sum over single layers, and empirical expected systemic losses stayed high after the 2008 crisis even when market volatility indices had relaxed. A tax proportional to each transaction's marginal systemic loss makes banks prefer safer counterparties; in agent-based simulations it reorganizes the network so that cascades become rare and loss tails thin, without the drop in lending volume that a uniform transaction (Tobin) tax causes.

## 4.11 Worked example

Thirty-six rain gauges lie in three climatic subregions. Their daily standardized rainfall anomalies over two years ($T = 730$) are generated as $x_{it} = 0.60\,F_{r(i),t} + 0.25\,G_t + 0.76\,\varepsilon_{it}$, where $F_r$ is a regional factor, $G$ a weak basin-wide factor and $\varepsilon$ local noise (all independent standard normal; the loadings give unit variance). (a) How many of the gauge pairs are significant at $p < 0.05$ individually, with Bonferroni, and with Benjamini–Hochberg at $Q = 0.05$? (b) What does the maximum spanning tree keep? (c) Do communities of the filtered network recover the regions?

```{code-cell} python
:tags: [hide-input]
# Rainfall correlation network: tests, filtering, MST and spectral modularity communities.
from scipy import stats
from scipy.sparse.csgraph import minimum_spanning_tree
rng = np.random.default_rng(42)
N, T, region = 36, 730, np.repeat([0, 1, 2], 12)
xy = np.array([[25, 70], [75, 72], [50, 25]])[region] + rng.normal(0, 9, (N, 2))     # gauge positions (km)
F, G = rng.normal(size=(3, T)), rng.normal(size=T)
X = 0.6 * F[region] + 0.25 * G + np.sqrt(1 - 0.36 - 0.0625) * rng.normal(size=(N, T))
R = np.corrcoef(X); iu = np.triu_indices(N, 1); r = R[iu]; m = r.size
p = 2 * stats.t.sf(np.abs(r * np.sqrt((T - 2) / (1 - r**2))), T - 2)                 # Equation (4.17)
order = np.argsort(p); passed = np.nonzero(p[order] <= np.arange(1, m + 1) * 0.05 / m)[0]
bh = np.zeros(m, bool); bh[order[:passed.max() + 1]] = True                            # Equation (4.19)
same = region[iu[0]] == region[iu[1]]
mst = minimum_spanning_tree(1 - R).tocoo()            # minimum of 1 - rho = maximum spanning tree of rho
W = np.zeros((N, N)); W[iu[0][bh], iu[1][bh]] = r[bh]; W += W.T                       # weighted BH network
def spectral_communities(A):          # split by the leading eigenvector of the modularity matrix while Q increases
    k = A.sum(axis=1); two_L = k.sum(); M = A - np.outer(k, k) / two_L
    todo, lab = [np.arange(len(A))], np.zeros(len(A), int)
    while todo:
        g = todo.pop(); Mg = M[np.ix_(g, g)] - np.diag(M[np.ix_(g, g)].sum(axis=1))
        s = np.where(np.linalg.eigh(Mg)[1][:, -1] >= 0, 1.0, -1.0)
        if np.einsum("i,ij,j->", s, Mg, s) / (2 * two_L) > 1e-9 and abs(s.sum()) < len(g):
            todo += [g[s > 0], g[s < 0]]; lab[g[s < 0]] = lab.max() + 1
    return lab, np.einsum("ij,ij->", M, lab[:, None] == lab[None, :]) / two_L       # Equation (4.15)
lab, Q = spectral_communities(W)
for name, val in (("m", m), ("raw", (p < 0.05).sum()), ("bonf", (p < 0.05 / m).sum()), ("bh", bh.sum()),
                  ("bh_in", (bh & same).sum()), ("bh_x", (bh & ~same).sum()), ("n_x", (~same).sum()),
                  ("mst_in", (region[mst.row] == region[mst.col]).sum()), ("ncom", lab.max() + 1), ("Q", Q),
                  ("rho_in", r[same].mean()), ("rho_x", r[~same].mean()),
                  ("purity", sum(np.bincount(region[lab == c]).max() for c in range(lab.max() + 1)) / N)):
    glue(f"we_{name}", float(val), display=False)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 4.2))
idx = np.argsort(lab, kind="stable")
fig.colorbar(axa.imshow(R[np.ix_(idx, idx)], cmap="RdBu_r", vmin=-1, vmax=1), ax=axa, shrink=0.8, label=r"$\rho_{ij}$")
axa.set(title="(a) Correlations, sorted by community", xlabel="Gauge", ylabel="Gauge"); axa.grid(False)
for (i, j), col, lw in [(e, "#c9c8c3", 0.5) for e in zip(iu[0][bh], iu[1][bh])] + [(e, ink, 1.4) for e in zip(mst.row, mst.col)]:
    axb.plot(*xy[[i, j]].T, color=col, lw=lw)
axb.scatter(*xy.T, c=[(c1, c2, c3, ink2)[c % 4] for c in lab], s=40, zorder=3, edgecolor="white")
axb.set(title="(b) BH-filtered links (grey) and MST (black)", xlabel="x (km)", ylabel="y (km)", aspect="equal")
plt.show()
```

*Figure 4.3. Correlation network of 36 synthetic rain gauges. (a) Correlation matrix ordered by the communities found by spectral modularity bisection; blocks of strong within-region correlation stand out against weak basin-wide correlation. (b) Gauge map with all links kept by Benjamini–Hochberg (grey), the maximum spanning tree (black) and node colors marking the detected communities.*

(a) There are $m = 36 \cdot 35/2 =$ {glue:text}`we_m:.0f` pairs. A single test at $p < 0.05$ needs $|t_s| > 1.96$, that is $|\rho| > 1.96/\sqrt{728 + 1.96^2} \approx 0.073$, and {glue:text}`we_raw:.0f` pairs pass. Bonferroni requires $p < 0.05/630 \approx 8 \times 10^{-5}$ and keeps {glue:text}`we_bonf:.0f`; Benjamini–Hochberg keeps {glue:text}`we_bh:.0f`. These include all {glue:text}`we_bh_in:.0f` within-region pairs (mean $\rho =$ {glue:text}`we_rho_in:.2f`) but also {glue:text}`we_bh_x:.0f` of the {glue:text}`we_n_x:.0f` cross-region pairs, whose mean correlation is only {glue:text}`we_rho_x:.3f`. Those cross links are not false positives: the weak basin-wide factor really correlates all gauges. With long records, significance says that a correlation exists, not that it is strong, and a filtered network can still be dense.

(b) The maximum spanning tree has $N - 1 = 35$ links, of which {glue:text}`we_mst_in:.0f` join gauges of the same region. It reveals the regional skeleton by construction, but it would draw a tree even through pure noise, so it is best read together with the significance filter.

(c) Using the correlations of the BH-significant links as weights, recursive spectral bisection (4.15) stops after {glue:text}`we_ncom:.0f` communities with modularity $Q =$ {glue:text}`we_Q:.2f`; the share of gauges whose community matches its region (purity) is {glue:text}`we_purity:.2f`. With unweighted links the weak cross-region links blur the structure, and the same algorithm can split a region in two: weights carry real information.

## 4.12 Key equations

- (4.1) Bipartite block adjacency; incidence matrix, Laplacian and line graph.
- (4.2) Degrees, strength, handshake lemma and density.
- (4.3) Walk counting by matrix powers; reciprocity.
- (4.4)–(4.5) Closeness and betweenness centrality; individual, average and overall clustering.
- (4.6)–(4.7) Erdős–Rényi ensembles, Poisson degrees and clustering; giant component.
- (4.8) Wigner's semicircle and Girko's circular law.
- (4.9) Friendship paradox in the configuration model.
- (4.10) Clustering and distance in the limits of the Watts–Strogatz model.
- (4.11)–(4.12) Scale-free degree distribution; preferential attachment and BA properties.
- (4.13) Laplacian properties for spectral bisection.
- (4.14)–(4.15) Similarity and linkage for hierarchical clustering; modularity.
- (4.16)–(4.18) Chi-squared, Pearson-t, two-group (t and Mann–Whitney) and Jarque–Bera tests.
- (4.19) Bonferroni and Benjamini–Hochberg corrections.
- (4.20)–(4.22) Co-evolution; general walker update; random walk and Laplacian transport.
- (4.23) Centralities from walkers that multiply or split: eigenvector, Katz, PageRank.
- (4.24)–(4.25) SIS thresholds on homogeneous and heterogeneous networks; mean-field SIR.
- (4.26)–(4.27) DebtRank dynamics, systemic impact and expected systemic loss.
- Inline in the text: threshold functions, superposition model, triadic-closure mean degree, edge betweenness, disparity filter, SI immunization threshold, voter interface density and multilayer tensors.

## 4.13 Check your understanding

1. A network of 50 rain gauges has 120 links. What are the mean degree and the density? If it were an ER network, what clustering coefficient would you expect?
2. In an ER network with $\langle k\rangle = 2$, what fraction of nodes belongs to the giant component? What fraction of nodes must be immunized at random to stop an SI outbreak in a network with $Np = 4$?
3. Two cliques of four nodes are joined by a single link. Compute the modularity of the split into the two cliques.
4. A contact network has $\langle k\rangle = 4$ and $\langle k^2\rangle = 40$. Compare its SIS threshold with that of an ER network of the same mean degree, and explain the difference.
5. Why is eigenvector centrality useless on a river network with links pointing downstream, and what does Katz prestige with $\alpha = 1$ measure there?
6. With 50 gauges, how many pair tests does a correlation network involve, and what p-value threshold does Bonferroni at $\alpha = 0.05$ impose? Why might Benjamini–Hochberg be preferred for exploration?

```{admonition} Answers
:class: dropdown
1. $\langle k\rangle = 2L/N = 4.8$ and $\rho = 120/1225 \approx 0.098$. For an ER network $C_i = p = \rho \approx 0.10$; observed clustering far above this signals local structure.
2. Solve $q = 1 - e^{-2q}$ by iteration: $q \approx 0.80$ (Figure 4.1b). The SI immunization threshold of Section 4.8 gives $\pi_c = 1 - 1/4 = 0.75$: three quarters of the nodes must be immunized.
3. $L = 6 + 6 + 1 = 13$. Each clique has 6 internal links and a degree sum of $3\cdot 4 + 1 = 13$. Summing (4.15) by community, $Q = \sum_c [L_c/L - (d_c/2L)^2] = 2\,[6/13 - (13/26)^2] \approx 0.42$.
4. By (4.24), $\lambda_c = 4/(40 - 4) \approx 0.11$, against $1/\langle k\rangle = 0.25$ for ER (where $\langle k^2\rangle = \langle k\rangle^2 + \langle k\rangle = 20$). The large second moment comes from hubs: an infection reaching a node arrives preferentially at high-degree nodes, which pass it on to many others.
5. Each reach points only to the next reach downstream, so no node can be revisited: $A$ is nilpotent, all eigenvalues are zero and the walker population dies out, giving zero eigenvector centrality. With births, $\mathbf x^* = (I + A + A^2 + \dots)\mathbf 1$ is finite for any $\alpha$, and with $\alpha = 1$ each node counts itself plus all nodes upstream of it, a discrete drainage area.
6. $m = 50\cdot 49/2 = 1225$ tests; Bonferroni requires $p \le 0.05/1225 \approx 4.1\times10^{-5}$. It guards against even one false link and loses power quickly; BH controls the expected share of false links among discoveries, keeping more real links when a few false ones are acceptable.
```

## 4.14 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 4.
- Newman, M. E. J. (2010). *Networks: An Introduction*. Oxford University Press.
- Watts, D. J., and Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks. *Nature*, 393, 440–442.
- Barabási, A.-L., and Albert, R. (1999). Emergence of scaling in random networks. *Science*, 286(5439), 509–512.
- Pastor-Satorras, R., and Vespignani, A. (2001). Epidemic spreading in scale-free networks. *Physical Review Letters*, 86(14), 3200–3203.
- Battiston, S., Puliga, M., Kaushik, R., Tasca, P., and Caldarelli, G. (2012). DebtRank: Too central to fail? Financial networks, the FED and systemic risk. *Scientific Reports*, 2, 541.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
