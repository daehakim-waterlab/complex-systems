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

# 7. Open Questions for Complexity Science

```{admonition} Read with
:class: note
Thurner, Hanel and Klimek (2018), Chapter 7.
```

```{admonition} Core ideas
:class: tip
1. The founding ideas of complexity science (networks, self-organized criticality, fitness landscapes, scaling, percolation) are decades old, which raises the fair question of whether the field still produces new concepts.
2. Data and computing power are no longer the bottleneck. What is missing is mathematics that turns observations of co-evolving systems into mechanisms and predictions.
3. Pattern recognition by machine learning is not the same as understanding: it does not by itself identify causes, scales and the rules by which states and interactions change each other.
4. The program of this book points to concrete next steps. The practical goal is to quantify how robust, resilient and efficient a system is, and how much systemic risk it carries.
```

## 7.1 An old field facing a fair question

Most of the concepts people associate with complex systems, from cellular automata and genetic algorithms to scale-free networks, sandpiles and econophysics, took shape in the 1980s and 1990s. Since then the research community has expanded from a handful of groups to large conferences and has refined the details, but growth in size is not growth in ideas. It is fair to ask whether the field has settled into refinement. The authors' answer is no, but with a condition: progress now depends on someone breaking out at specific points where the field is stuck, so that others can follow.

## 7.2 Plenty of data, too little theory

The situation has reversed since the early days. Sensors now record a large share of what moves on the planet and much of what does not; in hydrology, gauges, radar, satellites and soil-moisture networks produce more observations than any group can analyze by hand. Computers to store and process these records exist. The weak link is the conceptual and mathematical toolkit for extracting quantitative, predictive understanding from them. Machine learning is very good at learning patterns, whether to win at Go, translate text or flag anomalies in a time series. It does not, on its own, say which mechanisms produce a pattern, at which scales they act, or how the rules themselves shift as the system evolves. A complex system and its surroundings reshape each other as time goes on, and human intuition handles such co-evolution poorly. Hydrologists will recognize the warning against models that give the right answers for the wrong reasons.

## 7.3 Where the next steps lie

Read backward, the chapters of this book form an agenda. Scaling laws, especially in driven systems far from equilibrium, should be explained by mechanism rather than fitted (Chapters 2 and 3). The statistics of a driven system should follow from an understanding of how it is loaded and how it relaxes. Stochastic complex systems should be sorted into classes, so that a system's class reveals its statistics, which parameters matter and where it may tip (Chapter 6). Statistical mechanics and information theory should be generalized until they work for non-ergodic, path-dependent processes. The many models of evolution should be unified in one mathematical framework, with a formalism for states and interactions that update each other (Chapters 4 and 5). Success would yield a coherent theory, a basis for monitoring and controlling systemic risk, and a sense of what about evolution, innovation and creativity can be predicted at all. Such theory must stay tightly coupled to large data sets. The name "complexity science" may not survive, but the combination of mathematics, computation and data with deep knowledge of particular systems will stay a frontier for a long time.

## 7.4 Further reading

- Thurner, S., Hanel, R., and Klimek, P. (2018). *Introduction to the Theory of Complex Systems*. Oxford University Press. Chapter 7.
- Anderson, P. W. (1972). More is different. *Science*, 177(4047), 393–396.
- Mitchell, M. (2009). *Complexity: A Guided Tour*. Oxford University Press.
- Kirchner, J. W. (2006). Getting the right answers for the right reasons: Linking measurements, analyses, and models to advance the science of hydrology. *Water Resources Research*, 42, W03S04.

---

*Text: © Daeha Kim, CC BY-NC 4.0.*
