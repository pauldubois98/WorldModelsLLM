# From Tokens to States: LLMs as a Special Case of World Models and the Continuous Path Beyond

**Paul Dubois**  
*Opinion Paper — Draft*

---

## Abstract

The AI community has largely framed the relationship between large language models (LLMs) and world models as a dichotomy: LLMs predict tokens; world models simulate reality. Yann LeCun and others argue that reaching general intelligence requires abandoning the autoregressive token-prediction paradigm in favor of latent-space world models. We argue this framing is backwards and unnecessarily binary. We make three claims: **(1)** LLMs are already world models — specifically, they are a degenerate special case in which the world state space is the set of all token sequences and the only permitted action is appending one token; **(2)** world models are therefore a proper generalization of LLMs, not a replacement for them; **(3)** there exists a natural, continuous spectrum of architectures interpolating between standard next-token prediction and full latent-space world models, with multi-token prediction, future-summary prediction, and next-latent prediction as intermediate stations. Rather than an abrupt paradigm shift, the path to more powerful world modeling is a progressive relaxation of the constraints that define current LLMs.

---

## 1. Introduction

A "world model" in the AI literature refers to an internal model that tracks the state of an environment, predicts how that state evolves over time, and supports planning by allowing an agent to simulate the consequences of actions before taking them [Ha & Schmidhuber, 2018; LeCun, 2022]. By this definition, world models are agents' internal simulators of reality.

Large language models (LLMs), by contrast, are trained to predict the next token in a sequence. On the surface, these look like entirely different objects. This surface difference has led many researchers and practitioners — most vocally Yann LeCun — to argue that LLMs are *not* world models, that they are fundamentally incapable of becoming world models, and that a radical architectural departure is necessary [LeCun, 2022, 2024].

We argue this view is wrong, or at least imprecise. The dichotomy rests on an implicit assumption: that "world model" means a specific *type* of architecture operating over continuous latent states conditioned on agent actions. We show that this is a special point in a much larger design space, and that LLMs occupy a different, degenerate-but-valid point in the same space. The implication is not that LLMs are already good enough — they are not — but that the path from LLMs to more powerful world models is a *progressive extension*, not a clean break.

---

## 2. Formalizing World Models

A world model is standardly defined as a tuple $(S, A, T, \rho_0)$ where:

- $S$ is the **state space** — all possible states of the world
- $A$ is the **action space** — all actions an agent can take
- $T : S \times A \to \mathcal{P}(S)$ is the **transition function** — a probability distribution over next states given the current state and action
- $\rho_0 \in \mathcal{P}(S)$ is the **initial state distribution**

A world model supports planning by allowing an agent to query $T$ repeatedly, simulating a trajectory $(s_0, a_0, s_1, a_1, \ldots)$ in imagination before committing to actions in the real world.

```mermaid
graph LR
    S0["State s_t"] -->|"action a_t"| T["Transition\nT(s_t, a_t)"]
    T -->|"sample"| S1["State s_{t+1}"]
    S1 -->|"action a_{t+1}"| T2["Transition\nT(s_{t+1}, a_{t+1})"]
    T2 --> S2["State s_{t+2}"]
    
    style T fill:#4a90d9,color:#fff
    style T2 fill:#4a90d9,color:#fff
```

**Figure 1.** A world model iteratively applies the transition function to simulate multi-step trajectories in state space.

This formalism is intentionally general: $S$ can be a continuous vector space (as in model-based RL), a discrete symbol space (as in classical planning), or anything else. The key structural property is that the world model *tracks state* and *predicts its evolution*.

---

## 3. LLMs Are a Special Case of World Models

We now show that a standard autoregressive LLM fits exactly within this formalism — as a degenerate special case.

Let $V$ be the vocabulary (a finite set of tokens). Define:

- $S = V^*$ — the state space is the set of all finite token sequences (the current context)
- $A = V$ — the action space is the vocabulary: the only "action" is choosing the next token to append
- $T(s, a) = \delta_{s \cdot a}$ — the transition is deterministic: appending token $a$ to sequence $s$ yields $s \cdot a$ with probability 1
- The LLM itself provides $\pi : V^* \to \mathcal{P}(V)$ — the policy for choosing the next action (next token)

Under this reading, *running an LLM autoregressively is executing a planning agent in a text-state world model*. The "world" being modeled is the space of all possible continuations of text. The model predicts how that text-world evolves, one token at a time.

```mermaid
graph TD
    subgraph "LLM as World Model"
        S_t["State s_t\n= token sequence\n'The cat sat on the'"]
        A["Action a_t\n= next token\n'mat'"]
        S_t1["State s_{t+1}\n= extended sequence\n'The cat sat on the mat'"]
        
        S_t -->|"LLM policy π(·|s_t)"| A
        A -->|"deterministic append"| S_t1
    end
    
    style S_t fill:#e8f5e9,color:#333
    style S_t1 fill:#e8f5e9,color:#333
    style A fill:#fff3e0,color:#333
```

**Figure 2.** Under the world-model formalism, an LLM's state space is token sequences, its actions are individual tokens, and its transition is the deterministic append operation. The LLM itself provides the policy (next-token distribution), not the transition dynamics.

There is an important subtlety: in the standard world-model framing, the *transition* $T$ is the world's dynamics and the *policy* $\pi$ is the agent. In the LLM setting, the transition is trivial (just appending) and all the interesting content is in the policy. This means the LLM is simultaneously acting as the *world simulator* (by modeling the distribution over plausible continuations) and the *agent* (by selecting which continuation to generate). This conflation is a defining feature of the LLM special case.

### 3.1 What Makes LLMs a Degenerate Case

Compared to a general world model, LLMs impose three strong constraints:

| Constraint | General World Model | LLM |
|---|---|---|
| **State representation** | Arbitrary (continuous latent, multimodal, ...) | Discrete token sequence only |
| **Action granularity** | Semantic (agent actions that change the world) | One micro-token per step |
| **State persistence** | Explicit (stored state variable) | Implicit (re-derived from context each forward pass) |

These constraints are not bugs — they are design choices with real advantages (text is universal, autoregression is stable to train, transformer context is highly expressive). But they are constraints, and removing them leads to more powerful world models.

---

## 4. World Models Generalize LLMs

The containment claim follows directly from the above: every LLM can be embedded in the world-model formalism, but the converse is not true. World models over continuous latent spaces, or with multi-step lookahead, or conditioned on external actions, are strictly more general.

```mermaid
graph TD
    WM["<b>World Models</b><br/>arbitrary S, A, T<br/>latent state, action-conditioned<br/>multi-step planning"]
    LWM["<b>Latent Predictors</b><br/>continuous S<br/>multi-step T"]
    MTP["<b>Multi-Token Predictors</b><br/>S = token sequences<br/>predict k tokens per step"]
    LLM["<b>Standard LLMs</b><br/>S = token sequences<br/>predict 1 token per step<br/>no persistent state"]
    
    WM --> LWM --> MTP --> LLM

    style WM fill:#1a237e,color:#fff
    style LWM fill:#283593,color:#fff
    style MTP fill:#3949ab,color:#fff
    style LLM fill:#5c6bc0,color:#fff
```

**Figure 3.** LLMs are a strict subset of world models. Each level imposes additional constraints relative to the one above it. This is a containment hierarchy, not a replacement sequence.

This framing has an important implication: **every property that LLMs have demonstrated is a property that world models can have**. The extensive evidence that LLMs develop internal world representations — spatial layouts, temporal orderings, causal structures — is not evidence *against* the world-model framing; it is evidence that even the most constrained form of world model (the LLM special case) is powerful enough to learn rich internal state representations.

### 4.1 Empirical Evidence of World Models Within LLMs

Several lines of evidence support the claim that LLMs already build internal world-model representations in their hidden states, despite being trained only on next-token prediction:

- **OthelloGPT** [Li et al., 2023; Nanda et al., 2023]: a GPT trained *only* on Othello move sequences developed a linearly-decodable internal representation of the board state (>99% probe accuracy), despite never seeing any board descriptions in training. The world model is in the *activations*, not the tokens.
- **Chess LMs** [Karvonen, 2024]: the same finding replicates for chess — piece positions emerge as linear features in hidden states.
- **Spatial and temporal structure** [Gurnee & Tegmark, 2024]: large LLMs encode linear representations of geographic space and calendar time in their hidden state geometry.
- **Emergent response planning** [2502.06258]: LLMs' hidden representations encode *future* outputs beyond just the next token — the model implicitly plans ahead in latent space.

```mermaid
graph LR
    subgraph "Input layer"
        T1["e4"] --> T2["e5"] --> T3["Nf3"] --> T4["Nc6"]
    end
    
    subgraph "Hidden states (LLM internals)"
        H["Latent activations\nencode board state:\nwhich squares occupied,\nwhose pieces, legal moves"]
    end
    
    subgraph "Output layer"  
        O["Next move\ndistribution"]
    end
    
    T4 --> H --> O
    
    style H fill:#4caf50,color:#fff
```

**Figure 4.** In OthelloGPT and chess-playing LMs, the internal hidden states encode a structured world model of the board state, even though the model is trained only to predict the next legal move token. The world model is latent in the activations, not explicit in the text.

The key insight from this evidence is that **the text tokens are the interface, not the representation**. The actual world model lives in the hidden activations. This is why LLMs can exhibit structured reasoning about the world even though their inputs and outputs are discrete tokens.

---

## 5. The Continuous Spectrum

LeCun's position is that the gap between LLMs and true world models requires an architectural revolution: abandoning autoregressive token prediction in favor of joint-embedding predictive architectures (JEPA) that operate in latent space. We argue this misidentifies a gradient as a cliff.

There is a natural one-dimensional spectrum parameterized by *how much of the world's evolution is modeled per step*:

```mermaid
graph LR
    NTP["<b>NTP</b><br/>Predict 1 token<br/>text state<br/>(current LLMs)"]
    MTP["<b>MTP</b><br/>Predict k tokens<br/>text state<br/>(DeepSeek-V3,<br/>Meta MTP)"]
    FS["<b>Future Summary</b><br/>Predict compressed<br/>future representation<br/>text state"]
    NLP["<b>Next-Latent</b><br/>Predict next<br/>latent state<br/>(continuous S)"]
    JEPA["<b>JEPA</b><br/>Predict latent state<br/>conditioned on actions<br/>(LeCun's goal)"]

    NTP -->|"relax step<br/>granularity"| MTP
    MTP -->|"compress<br/>prediction target"| FS
    FS -->|"move to<br/>latent state"| NLP
    NLP -->|"add action<br/>conditioning"| JEPA

    style NTP fill:#e3f2fd,color:#333
    style MTP fill:#bbdefb,color:#333
    style FS fill:#90caf9,color:#333
    style NLP fill:#42a5f5,color:#333
    style JEPA fill:#1565c0,color:#fff
```

**Figure 5.** The spectrum from standard LLMs (NTP) to JEPA-style world models. Each step relaxes one constraint of the LLM special case. This spectrum is already being populated by current research — it is not hypothetical.

Each step on this spectrum corresponds to relaxing one of the LLM constraints identified in Section 3:

**NTP → MTP**: Relax the "one token per step" constraint. Predict $k$ tokens per forward pass, either with independent heads [Meta, 2404.19737] or with structured multi-step rollout [Microsoft LSE-MTP, 2604.06155]. The model must now represent a $k$-step trajectory, not just the next token. Empirically, MTP induces more structured latent representations [2604.06155].

**MTP → Future Summary**: Instead of predicting $k$ raw tokens, predict a compressed representation of the future — for instance, a summary of the next paragraph, or an embedding of future context [2510.14751]. This begins to decouple the prediction target from the surface token space.

**Future Summary → Next-Latent**: Move the state from token sequences to continuous latent vectors. The model predicts in embedding space rather than token space [2511.05963 — "Next-Latent Prediction Transformers"]. This is the key transition from discrete-state to continuous-state world models.

**Next-Latent → JEPA**: Add conditioning on external actions. The model now predicts how the latent state evolves *given what an agent does*, enabling genuine closed-loop planning. This is LeCun's JEPA objective [LeCun, 2022].

### 5.1 Evidence That the Intermediate Points Work

This spectrum is not hypothetical — each intermediate point has been instantiated:

- **MTP**: DeepSeek-V3 and Meta's MTP paper demonstrate better sample efficiency and reasoning; MTP has been shown theoretically to induce belief-state representations [2604.06155].
- **Future Summary**: "Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries" (2510.14751) shows that predicting compressed future summaries improves long-range coherence.
- **Next-Latent**: "Next-Latent Prediction Transformers Learn Compact World Models" (2511.05963) demonstrates that predicting in latent space rather than token space yields more robust world-model representations.
- **LLM-JEPA** (2509.14252): directly grafts JEPA-style latent prediction onto an LLM backbone.

The fact that researchers are building and evaluating these intermediate architectures — and finding that each step helps — is strong empirical support for the claim that the spectrum is real and traversable.

---

## 6. Why LeCun's Framing Is Unhelpfully Binary

LeCun's core argument has two parts: (1) LLMs predict tokens, not world states, so they cannot plan; (2) we need JEPA-style latent world models instead. Our analysis reveals a gap in this argument.

**On (1)**: LLMs do predict world states — the states are token sequences, and the evidence in Section 4.1 shows that rich non-textual world state (board positions, spatial layouts) is linearly encoded in the activations. The framing "tokens, not states" conflates the *interface* (tokens) with the *representation* (latent activations). Planning via chain-of-thought is exactly the LLM's way of externalizing latent planning into the token stream, compensating for the lack of persistent state.

**On (2)**: JEPA is not a binary choice with LLMs — it is a point further along the spectrum described in Section 5. The question is not "LLMs vs. JEPA" but "how far along the spectrum do we need to go for a given task?" Many tasks can be handled well at the MTP or Future-Summary level; not every task requires full action-conditioned latent-space planning.

```mermaid
quadrantChart
    title LeCun's framing vs. spectrum framing
    x-axis "Discrete token state" --> "Continuous latent state"
    y-axis "Single-step prediction" --> "Multi-step planning"
    quadrant-1 LeCun's target
    quadrant-2 Missing intermediate
    quadrant-3 LeCun's starting point
    quadrant-4 Unusual
    Standard LLMs: [0.05, 0.05]
    MTP: [0.1, 0.3]
    Future Summary: [0.2, 0.5]
    Next-Latent Prediction: [0.7, 0.5]
    LLM-JEPA: [0.75, 0.7]
    JEPA / V-JEPA: [0.9, 0.9]
```

**Figure 6.** Positioning architectures on a 2D design space (state type × planning horizon). LeCun frames the choice as lower-left vs. upper-right. The spectrum view reveals a populated intermediate region that LeCun's binary framing ignores.

The binary framing also has practical costs: it suggests that practitioners using LLMs for tasks that *do* benefit from world-model reasoning should switch architectures wholesale, rather than adopting targeted improvements (MTP, chain-of-thought, scratchpad reasoning, latent thinking tokens) that move along the spectrum cheaply.

---

## 7. Implications

### 7.1 Research Prioritization

If the spectrum framing is correct, research should focus on understanding which tasks require which level of world-model sophistication. Not every task needs action-conditioned latent planning. Identifying the minimum necessary level avoids over-engineering.

### 7.2 Architectural Continuity

The spectrum suggests that training recipes, data, and insights transfer across the spectrum. A model trained at the MTP level is a good initialization for next-latent prediction. This continuity is invisible in LeCun's binary framing, where switching to JEPA would require retraining from scratch.

### 7.3 Evaluating World-Model Capacity

The evidence from OthelloGPT and related work suggests that probing internal activations is a better measure of world-model capacity than behavioral benchmarks alone. An LLM can fail a behavioral planning task while still having a rich internal world model — and vice versa, a model can pass a behavioral task via heuristic shortcuts without a coherent world model. Evaluation should separate these.

### 7.4 Chain-of-Thought as Compensatory Mechanism

Chain-of-thought (CoT) reasoning, scratchpads, and extended thinking [DeepSeek-R1, OpenAI o1/o3] can be understood as compensating for the LLM constraint of "one micro-step per forward pass." By generating explicit intermediate reasoning tokens, the model effectively increases its planning horizon within the token-state world model. This is a path along the spectrum *within* the LLM special case, before requiring architectural change.

---

## 8. Conclusion

We have argued for three claims:

1. **LLMs are world models** — specifically, autoregressive LLMs fit exactly within the world-model formalism with a token-sequence state space, token-append transition, and one-step-ahead prediction.

2. **World models generalize LLMs** — world models are a strictly larger class; LLMs are the degenerate special case with the most constrained state space, smallest prediction step, and no persistent state. The class containment is LLMs ⊂ latent predictors ⊂ action-conditioned world models.

3. **The path from LLMs to powerful world models is continuous** — a spectrum of intermediate architectures (MTP, future summaries, next-latent prediction, LLM-JEPA, JEPA) populates the design space between the two poles. Each step relaxes one constraint of the LLM special case, and each step is already instantiated in the literature.

The consequence is a reframing of the LLMs-vs-world-models debate: the question is not *whether* to abandon LLMs for world models, but *how far along the spectrum* to move for a given task. This is an engineering question with empirical answers, not a philosophical conflict requiring a clean break.

LeCun is right that the ultimate goal of action-conditioned latent-space world models is beyond what current LLMs can do. But the path there is a gradient ascent, not a discontinuous jump.

---

## References

- Ha & Schmidhuber (2018). World Models. *arXiv:1803.10122*.
- LeCun (2022). A Path Towards Autonomous Machine Intelligence.
- Li et al. (2023). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. *ICLR 2023*.
- Nanda et al. (2023). Emergent Linear Representations in World Models of Self-Supervised Sequence Models. *BlackboxNLP 2023*. arXiv:2309.00941.
- Karvonen (2024). Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models. arXiv:2403.15498.
- Gurnee & Tegmark (2024). Language Models Represent Space and Time. *ICLR 2024*.
- Meta (2024). Better & Faster Large Language Models via Multi-Token Prediction. arXiv:2404.19737.
- Microsoft Research (2025). Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement. arXiv:2604.06155.
- (2024). Next-Latent Prediction Transformers Learn Compact World Models. arXiv:2511.05963.
- (2025). Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries. arXiv:2510.14751.
- (2025). LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architecture. arXiv:2509.14252.
- Li et al. (2025). From Word to World: Can LLMs be Implicit Text-based World Models? *ACL 2026*. arXiv:2512.18832.
- (2025). Emergent Response Planning in LLM. arXiv:2502.06258.
- (2025). Beyond Next-Token Prediction: A Standards-Aligned Survey of LLM Failure Modes and the Potential Role of World Models. *Electronics 15(5):966*.
- (2025). From Next Token Prediction to STRIPS World Models. arXiv:2509.13389.
