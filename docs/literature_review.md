# Research literature: memory and forgetting

This is an initial source-checked comparison, not an exhaustive systematic review. No novelty claim is justified without a broader search and direct experiments.

| Work | Established approach | Relationship to MnemoAI |
|---|---|---|
| [MemoryBank: Enhancing Large Language Models with Long-Term Memory](https://arxiv.org/abs/2305.10250) (Zhong et al.) | Uses a forgetting-curve-inspired memory update with time and reinforcement. | Directly relevant prior art: decay plus reinforcement is already present in the literature. Our proposed combination remains unimplemented and must be compared carefully. |
| [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) (Park et al.) | Memory retrieval combines recency, importance and relevance; agents also reflect on experiences. | Related to scoring memories, though a retrieval ranking is not automatically a capacity-eviction policy. |
| [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (Packer et al.) | Manages context using an OS-inspired hierarchy and movement between memory tiers. | Shows a different memory-management approach; moving information across tiers is not equivalent to deleting it. |
| [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813) (Wu et al.) | Evaluates long-term memory tasks including updates, temporal reasoning, and abstention. | Supplies our benchmark, not a proposed forgetting policy. Session-retrieval recall alone does not measure question answering. |

MnemoAI proposes to study adaptive decay, associative reinforcement and contradiction-aware updates under shared resource constraints. Whether any precise implementation is new or useful remains an open empirical and literature-review question. Selective forgetting can discard useful historical facts, and contradiction detection can misinterpret changes as errors; these risks need dedicated evaluation.

## Biological inspiration and limits

| Cognitive phenomenon | Research source | Relevance and qualification |
|---|---|---|
| Forgetting over time | [Murre and Dros (2015), Replication and Analysis of Ebbinghaus' Forgetting Curve](https://pubmed.ncbi.nlm.nih.gov/26148023/) | Observes forgetting in a single-person replication; it does not establish one universal exponential law. |
| Consolidation | [Alger et al. (2015), The role of sleep in human declarative memory consolidation](https://pubmed.ncbi.nlm.nih.gov/25227928/) | Reviews stabilization and reorganization in human declarative memory; our proposed computer updates do not simulate sleep. |
| Associative memory | [Henke et al. (1999), Human hippocampus associates information in memory](https://pubmed.ncbi.nlm.nih.gov/10318979/) | Reports brain activity associated with forming semantic associations; a vector similarity graph is only a computational analogy. |
| Reinforcement through retrieval | [Roediger and Karpicke (2006), The Power of Testing Memory](https://pubmed.ncbi.nlm.nih.gov/26151629/) | Reviews how retrieval practice can improve retention; not every exposure or retrieval has the same effect. |
| Selective forgetting | [Anderson, Bjork and Bjork (2000), Retrieval-induced forgetting](https://pubmed.ncbi.nlm.nih.gov/11082860/) | Reports that retrieving some information can impair recall of related material. Suppressed accessibility does not necessarily mean physical deletion. |

These sources provide conceptual inspiration, not evidence that MnemoAI models human neurons or reproduces human memory. The proposed integration and evaluation are research objectives; novelty and effectiveness remain unproven.
