# From Tokens to States: LLMs as a Special Case of World Models and the Continuous Path Beyond

**Paul Dubois**
*Opinion Paper — Draft, June 2026*

---

## Abstract

The AI community has framed the relationship between large language models (LLMs) and world models as a dichotomy: LLMs predict tokens; world models simulate reality. LeCun (2022) argues that reaching general intelligence requires abandoning autoregressive token prediction in favor of latent-space architectures. We argue this framing is unnecessarily binary. We make three claims: **(1)** LLMs are already world models — a degenerate special case in which the world state space is the set of all token sequences and the only permitted action is appending one token; **(2)** world models are therefore a strict generalization of LLMs, not a replacement; **(3)** there is a natural continuous spectrum from NTP to JEPA, with multi-token prediction, future-summary prediction, and next-latent prediction as intermediate stations already populated by current research. Moving along this spectrum relaxes the LLM constraints one by one — but also progressively surrenders the two practical advantages that make LLMs trainable at scale: internet-scale self-supervised data, and a transformer architecture co-designed for discrete token prediction. We examine both as open research questions: the data question (the cliff from self-supervised text to instrumented action-labeled environments) and the architecture question (whether the transformer generalizes to continuous-state prediction, or whether a new primitive is needed).
---

## 1. Introduction

A *world model* tracks the state of an environment, predicts how it evolves over time, and supports planning by simulating the consequences of actions (Ha & Schmidhuber, 2018; LeCun, 2022). LLMs, trained to predict the next token in a sequence, look like an entirely different object. LeCun's (2022) position paper formalizes this intuition: his Joint Embedding Predictive Architecture (JEPA) predicts in latent space rather than token space, conditioned on agent actions, and he explicitly contrasts "word models" with "world models." His claim is that token prediction cannot yield the structured representations needed for planning and reasoning.

We argue this framing is imprecise. "World model" is not the name of a specific architecture — it is a formal class parameterized by a state space, an action space, and a transition function. LLMs are a member of this class with specific, restrictive choices for each parameter. The implication is not that LLMs are good enough, but that the path to more powerful world models is a progressive relaxation of those choices, not a clean break.

The key empirical support for this view comes from mechanistic interpretability: LLMs trained only on token sequences demonstrably build internal world-model representations in their hidden activations. OthelloGPT (Li et al., 2023; Nanda et al., 2023) encodes the full Othello board state linearly in its activations at >99% accuracy, despite seeing only move tokens. Chess-playing LMs (Karvonen, 2024) replicate this. Llama-2 encodes linear representations of geographic space and calendar time (Gurnee & Tegmark, 2024). These results show that the world model is in the activations, not the tokens — the tokens are the interface, not the representation.

The continuous-spectrum view is also supported by recent architectures: multi-token prediction (Gloeckle et al., 2024), future-summary prediction (Mahajan et al., 2025), and next-latent prediction (Teoh et al., 2025) each populate a point between standard NTP and JEPA. Li et al. (2026) empirically confirm that LLMs can function as text-based world models at sufficient scale. No prior work, to our knowledge, makes the formal containment claim or unifies these architectures under a single spectrum argument.

---

## 2. LLMs as a Special Case of World Models

### 2.1 The World Model Formalism

A world model is a tuple $(S, A, T, \rho_0)$ where $S$ is the state space, $A$ the action space, $T : S \times A \to \mathcal{P}(S)$ the transition function, and $\rho_0$ the initial state distribution. Planning proceeds by iterative querying of $T$ to simulate a trajectory $(s_0, a_0, s_1, a_1, \ldots)$ in imagination before committing to real actions (Ha & Schmidhuber, 2018).

```mermaid
graph LR
    S0["State s_t"] -->|"action a_t"| T["Transition T(s_t, a_t)"]
    T -->|"sample"| S1["State s_{t+1}"]
    S1 -->|"action a_{t+1}"| T2["Transition T(s_{t+1}, a_{t+1})"]
    T2 --> S2["State s_{t+2}"]
    style T fill:#4a90d9,color:#fff
    style T2 fill:#4a90d9,color:#fff
```

**Figure 1.** A world model iteratively applies the transition function to simulate multi-step trajectories. State and action spaces are left intentionally abstract.

### 2.2 The Formal Embedding of LLMs

> **Claim 1 (novel):** Every autoregressive LLM can be formally embedded in the world-model formalism.

Let $V$ be the vocabulary (a finite set of tokens). Define:

- $S = V^*$ — the state space is the set of all finite token sequences (the current context)
- $A = V$ — the only "action" is choosing the next token
- $T(s, a) = \delta_{s \cdot a}$ — the transition is *deterministic*: appending token $a$ to sequence $s$ yields $s \cdot a$
- The LLM provides $\pi_\theta : V^* \to \mathcal{P}(V)$ — the policy for selecting the next action

```mermaid
graph TD
    subgraph "LLM as World Model"
        S_t["State s_t\n= token sequence\n'The cat sat on the'"]
        A["Action a_t\n= next token\n'mat'"]
        S_t1["State s_{t+1}\n= 'The cat sat on the mat'"]
        S_t -->|"LLM policy π(·|s_t)"| A
        A -->|"deterministic append"| S_t1
    end
    style S_t fill:#e8f5e9,color:#333
    style S_t1 fill:#e8f5e9,color:#333
    style A fill:#fff3e0,color:#333
```

**Figure 2.** The LLM as world model: state = token sequence, action = next token, transition = deterministic append.

One subtlety: in a standard world model, $T$ encodes external world dynamics and $\pi$ is the agent. In the LLM case, the transition is trivial (append) and all content is in the policy — the LLM simultaneously acts as world simulator and agent. This conflation is a defining feature of the LLM special case.

### 2.3 The Containment Claim and Its Constraints

> **Claim 2 (novel):** World models are a strict generalization of LLMs: LLMs $\subset$ World Models.

The containment is strict because general world models over continuous state spaces, conditioned on external actions, are not LLMs. Compared to a general world model, LLMs impose five constraints:

| Constraint | General World Model | LLM |
|---|---|---|
| **State representation** | Arbitrary — continuous, multimodal, latent | Discrete token sequences only |
| **Action granularity** | Semantic agent actions | One micro-token per step |
| **State persistence** | Explicit stored variable | Re-derived from context each pass |
| **Training supervision** | Paired (state, action, next state) tuples | Next-token prediction on raw text |
| **Layer architecture** | Open — SSMs, diffusion nets, hierarchical encoders | Transformer, co-designed for discrete tokens |

The last two constraints are tightly coupled and explain why LLMs have scaled so well: NTP on text requires no labels, no sensors, no instrumented environments — only internet text (~10¹³ tokens). The transformer architecture was co-evolved with this objective, making the pairing exceptionally efficient. These are not bugs — but they are constraints, and relaxing them is what moving up the spectrum means.

```mermaid
graph TD
    subgraph WM["World Models  —  arbitrary S, A, T"]
        JEPA1(("I-JEPA"))
        JEPA2(("V-JEPA 2"))
        JEPA3(("Genie 3"))
        JEPA4(("Cosmos"))
        subgraph LP["Latent Predictors  —  continuous S, multi-step T"]
            NL1(("NextLat"))
            NL2(("LLM-JEPA"))
            subgraph MTP_class["Multi-Token Predictors  —  token state, k-step"]
                MTP1(("DeepSeek-V3"))
                MTP2(("Ling-V2"))
                subgraph NTP_class["Standard LLMs  —  token state, 1-step"]
                    LLM1(("GPT-4o"))
                    LLM2(("Claude"))
                    LLM3(("Mistral"))
                    LLM4(("Llama"))
                    LLM5(("Gemini"))
                end
            end
        end
    end
    style WM fill:#e8eaf6,stroke:#1a237e,color:#1a237e
    style LP fill:#c5cae9,stroke:#283593,color:#283593
    style MTP_class fill:#9fa8da,stroke:#3949ab,color:#1a237e
    style NTP_class fill:#7986cb,stroke:#5c6bc0,color:#fff
    style LLM1 fill:#3949ab,stroke:#1a237e,color:#fff
    style LLM2 fill:#3949ab,stroke:#1a237e,color:#fff
    style LLM3 fill:#3949ab,stroke:#1a237e,color:#fff
    style LLM4 fill:#3949ab,stroke:#1a237e,color:#fff
    style LLM5 fill:#3949ab,stroke:#1a237e,color:#fff
    style MTP1 fill:#5c6bc0,stroke:#283593,color:#fff
    style MTP2 fill:#5c6bc0,stroke:#283593,color:#fff
    style NL1 fill:#7986cb,stroke:#3949ab,color:#fff
    style NL2 fill:#7986cb,stroke:#3949ab,color:#fff
    style JEPA1 fill:#9fa8da,stroke:#283593,color:#1a237e
    style JEPA2 fill:#9fa8da,stroke:#283593,color:#1a237e
    style JEPA3 fill:#9fa8da,stroke:#283593,color:#1a237e
    style JEPA4 fill:#9fa8da,stroke:#283593,color:#1a237e
```

**Figure 3.** Containment hierarchy as nested sets. LLMs (innermost) are the most constrained special case. Each outer ring relaxes one constraint. This is a *subset* relation, not a replacement.

### 2.4 Empirical Support: World Models Inside LLMs

This framing predicts that LLMs should develop internal world-model representations in their hidden activations — and they do. OthelloGPT (Li et al., 2023; Nanda et al., 2023) is the cleanest demonstration: trained only on move tokens, its hidden activations encode the full board state linearly at >99% accuracy. The world model is in the *activations*, not in the tokens — the tokens are the interface ($A = V$), while the latent world state lives in the hidden states.

```mermaid
graph TD
    subgraph LLM["OthelloGPT (standard transformer)"]
        direction TB
        EMB["<b>Input embedding layer</b><br/>Move tokens → token vectors"]
        TRF["<b>Transformer layers</b><br/>─────────────────────────────<br/>Hidden activations encode world state:<br/>board position · piece ownership · legal moves<br/><i>(linearly decodable at &gt;99% accuracy)</i>"]
        HEAD["<b>Output head</b><br/>Hidden state → next move distribution"]
        EMB -->|"residual stream"| TRF
        TRF -->|"residual stream"| HEAD
    end
    style EMB fill:#1565c0,color:#fff
    style TRF fill:#2e7d32,color:#fff
    style HEAD fill:#1565c0,color:#fff
    style LLM fill:#f5f5f5,stroke:#888
```

**Figure 4.** OthelloGPT is a standard transformer trained only on move tokens. The token interface (blue) handles discrete move symbols; the transformer layers (green) are where the world model resides. This maps directly to Claim 1: tokens are the action space $A = V$; the latent world state lives in the hidden activations.

The same structure appears at scale: Gurnee & Tegmark (2024) show Llama-2 encodes linear representations of geographic space and calendar time; Dong et al. (2025) show prompt-level hidden states encode global attributes of the entire future response, not just the next token. The consistent pattern is that LLMs develop internal world representations far richer than their token-level objective requires.

---

## 3. The Continuous Spectrum

> **Claim 3 (novel framing):** There is a natural continuous spectrum running from NTP to JEPA, with each step relaxing exactly one LLM constraint. Moving along this spectrum also progressively sacrifices the two practical advantages that make LLMs trainable at scale: internet-scale self-supervised data, and a well-matched transformer architecture.

```mermaid
graph LR
    NTP["<b>NTP · LLMs</b><br/>GPT-4o · Claude · Llama<br/>────────────────<br/>Predict: 1 next token<br/>Data: internet text · ~10¹³<br/>Arch: transformer ✓✓✓"]
    MTP["<b>MTP</b><br/>DeepSeek-V3 · Ling-V2<br/>────────────────<br/>Predict: k next tokens<br/>Data: internet text · ~10¹³<br/>Arch: transformer ✓✓✓"]
    FS["<b>Future Summary</b><br/>Mahajan et al., 2025<br/>────────────────<br/>Predict: compressed future<br/>Data: internet text · ~10¹²<br/>Arch: transformer ✓✓"]
    NLP["<b>Next-Latent</b><br/>NextLat · LLM-JEPA<br/>────────────────<br/>Predict: next latent state<br/>Data: self-supervised · ~10¹¹<br/>Arch: transformer? ✓"]
    JEPA["<b>JEPA</b><br/>I-JEPA · V-JEPA 2 · Cosmos<br/>────────────────<br/>Predict: action → latent<br/>Data: instrumented envs · ~10⁹<br/>Arch: open question"]
    NTP -->|"relax step<br/>granularity"| MTP
    MTP -->|"compress<br/>prediction target"| FS
    FS -->|"move to<br/>latent state"| NLP
    NLP -->|"add action<br/>conditioning"| JEPA
    style NTP fill:#e3f2fd,color:#1a237e
    style MTP fill:#bbdefb,color:#1a237e
    style FS fill:#90caf9,color:#1a237e
    style NLP fill:#42a5f5,color:#fff
    style JEPA fill:#1565c0,color:#fff
```

**Figure 5.** The spectrum from LLMs to JEPA. Each node shows the prediction objective, training data scale, and architecture fit. Moving right relaxes one world-model constraint but also degrades both LLM practical advantages.

### 3.1 Step-by-Step Analysis

**NTP → MTP** relaxes the "one token per step" constraint. Gloeckle et al. (2024) show that predicting the next $k$ tokens simultaneously via $k$ independent heads improves reasoning and code performance (+15% on MBPP; adopted in DeepSeek-V3). Zhong et al. (2026) provide the theoretical mechanism: MTP promotes convergence toward internal belief states via representational contractivity. This step costs nothing in data or architecture — same internet-scale text, same transformer, only $k-1$ extra output heads. It is a near-free upgrade.

**MTP → Future Summary** decouples the prediction target from the token space. Mahajan et al. (2025) train an auxiliary head to predict a compressed representation of the long-term future (bag-of-words or reverse-LM embedding), improving math and reasoning at 3B–8B scale. Training data remains internet text with modest preprocessing; architecture is unchanged.

**Future Summary → Next-Latent** moves the prediction target fully out of token space. Teoh et al. (2025) propose NextLat: a transformer trained to predict its own next latent state, improving planning performance and inference speed (up to 3.3×). Crucially, this step can still train on internet-scale text — supervision comes from the model's own hidden states. However, the architecture fit weakens: predicting continuous latent vectors rather than discrete tokens requires diffusion-style output heads or other adaptations, and the transformer's inductive bias is no longer perfectly matched.

**Next-Latent → JEPA** is where both practical advantages collapse simultaneously. LeCun's (2022) JEPA predicts the latent state of a future observation conditioned on an external agent action. Training now requires paired (observation, action, next observation) sequences from instrumented environments — orders of magnitude scarcer than text (~10⁹ samples vs ~10¹³ tokens). And the right architecture is an open question: existing JEPA models (I-JEPA, V-JEPA 2) work around this by re-discretizing inputs as image or video patches, effectively moving back toward the discrete-token end of the spectrum. Whether the transformer generalizes to truly continuous action-conditioned dynamics remains unresolved.

### 3.2 The Data Question

The first three steps on the spectrum — NTP, MTP, and Future Summary — all train on internet text, either directly or with modest preprocessing. Even Next-Latent prediction can use internet-scale corpora: the supervision signal comes from the model's own hidden states, not from external labels. This is a crucial observation: moving to latent-state prediction does not require giving up internet-scale data, only changing the prediction target.

The real data cliff is at the final step. JEPA requires paired (observation, action, next observation) sequences from instrumented environments — robotics rigs, driving simulators, game engines, or video with inferred agent actions. Such data is orders of magnitude scarcer than text (~10⁹ samples vs ~10¹³ tokens). V-JEPA 2 (Meta, 2025) approximates this by treating each video frame transition as an implicit action, but this is a workaround: true action-conditioned world models require environments that expose which action caused each transition.

The practical bottleneck therefore *shifts* as you move up the spectrum: at the LLM end it is compute; at the JEPA end it is data collection and environment instrumentation. This asymmetry is underappreciated in debates that frame the gap as purely architectural.

### 3.3 The Architecture Question

The transformer's success with text is not accidental — the architecture and the task were co-designed. Self-attention over discrete positional embeddings, parallelized teacher-forcing, and a softmax prediction head are all engineered for sequences of discrete tokens.

So far, the transformer has extended further than expected, but via a recurring workaround: re-discretization. Vision Transformers (Dosovitskiy et al., 2021) split images into fixed-size patches and treat each as a token. V-JEPA 2 does the same for video. In both cases the transformer processes a *discretized approximation* of a continuous input, not a truly continuous state. The architecture's strength remains coupled to the discrete-token assumption.

At the far end of the spectrum, several alternatives have been proposed: state space models (Mamba) for explicit continuous-state recurrence; diffusion transformers (DiT) for continuous output prediction; hierarchical architectures for multi-scale temporal planning. It is reasonable speculation that what is missing for continuous-latent world models to take off is an analogous *moment of crystallization* — a single architecture as well-matched to continuous sequential prediction as the transformer is to discrete tokens. The field may be at a similar stage to NLP before 2017: multiple competing approaches, each solving part of the problem, waiting for the unifying abstraction.

The data and architecture gaps interact: a better architecture for continuous-state prediction could reduce the need for action-labeled data by learning more efficiently from self-supervised signals. Progress likely requires advances on both fronts simultaneously.

### 3.4 LeCun's Critique Revisited

LeCun's (2022) argument has two parts: (1) LLMs predict tokens, not world states, so they cannot plan; (2) JEPA is the right alternative paradigm. The spectrum view dissolves both.

**On (1).** The "tokens, not states" claim conflates the *interface* with the *representation*. As Section 2.4 shows, OthelloGPT and chess models encode rich world-state structure linearly in the hidden activations — not in the tokens. The tokens are the action space $A = V$; the world model is in the hidden states. LeCun's critique applies to the interface, not the internal representation.

**On (2).** Chain-of-thought (CoT) and extended thinking (DeepSeek-R1, OpenAI o3) can be understood as LLMs moving along the spectrum's step-granularity axis *without architectural change*: generating intermediate reasoning tokens increases the effective planning horizon within the token-state world model. Dong et al. (2025) show that even without CoT, the hidden state already encodes a rough plan for the full response. JEPA is not a different paradigm — it is the far end of the same spectrum.

```mermaid
quadrantChart
    title Architecture design space: state type vs. planning horizon
    x-axis "Discrete token state" --> "Continuous latent state"
    y-axis "Single-step prediction" --> "Multi-step planning"
    quadrant-1 Full world models
    quadrant-2 Long-horizon token planners
    quadrant-3 Standard next-token prediction
    quadrant-4 Latent one-step predictors
    Standard LLMs: [0.1, 0.1]
    Chain of Thought: [0.15, 0.4]
    MTP: [0.18, 0.58]
    Future Summary: [0.42, 0.64]
    Next-Latent Prediction: [0.68, 0.62]
    LLM-JEPA: [0.78, 0.74]
    JEPA / V-JEPA 2: [0.9, 0.9]
```

**Figure 6.** Architectures in the (state type × planning horizon) design space. The diagonal traces the spectrum of Section 3. CoT sits directly above Standard LLMs — it increases planning horizon without changing the state type. The spectrum reveals a densely populated intermediate region that LeCun's binary framing overlooks.

---

## 4. Discussion and Conclusion

We have shown that LLMs are world models — constrained ones — and that world models are their generalization. The practical consequence is that the question is not *whether* to abandon LLMs for world models, but *how far along the spectrum* a given task requires. Multi-step reasoning tasks may be well-served by MTP or CoT; long-horizon physical simulation requires the JEPA end. Each step along the spectrum is also a natural initialization for the next, suggesting an incremental transition rather than a cold start.

The two open questions that define the research frontier are treated in Sections 3.2 and 3.3. The intermediate spectrum steps (MTP through Next-Latent) are particularly attractive because they preserve both LLM practical advantages — internet-scale self-supervised training and a well-matched transformer architecture — while improving world-model capacity. The true break comes at the JEPA step, where both advantages disappear simultaneously: training data becomes scarce and the right architecture is unknown. What may be needed is not just more data but a new architectural primitive for continuous-state prediction, analogous to what the transformer was for text.

LeCun is right that the ultimate goal — action-conditioned latent-space world models capable of closed-loop planning — is beyond current LLMs. But the path there is gradient ascent, not a discontinuous jump. The open questions are what data and what architecture; the destination is already clear.

---

*This opinion paper was written with the assistance of Claude — itself a world model, albeit a special case constrained to natural language.*

---

## References

[1] Ha, D., & Schmidhuber, J. (2018). World Models. *arXiv:1803.10122*.

[2] LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. *OpenReview*, v0.9.2.

[3] Li, K., Hopkins, A.K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2023). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. *ICLR 2023*. arXiv:2210.13382.

[4] Nanda, N., Lee, A., & Wattenberg, M. (2023). Emergent Linear Representations in World Models of Self-Supervised Sequence Models. *BlackboxNLP, EMNLP 2023*. arXiv:2309.00941.

[5] Karvonen, A. (2024). Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models. arXiv:2403.15498.

[6] Gurnee, W., & Tegmark, M. (2024). Language Models Represent Space and Time. *ICLR 2024*. arXiv:2310.02207.

[7] Gloeckle, F., Youbi Idrissi, B., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & Faster Large Language Models via Multi-token Prediction. *ICML 2024*. arXiv:2404.19737.

[8] DeepSeek-AI. (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437.

[9] Teoh, J., Tomar, M., Ahn, K., Hu, E.S., Pearce, T., Sharma, P., Krishnamurthy, A., Islam, R., Lamb, A., & Langford, J. (2025). Next-Latent Prediction Transformers Learn Compact World Models. arXiv:2511.05963.

[10] Mahajan, D., Goyal, S., Youbi Idrissi, B., Pezeshki, M., Mitliagkas, I., Lopez-Paz, D., & Ahuja, K. (2025). Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries. arXiv:2510.14751.

[11] Dong, Z., Zhou, Z., Liu, Z., Yang, C., & Lu, C. (2025). Emergent Response Planning in LLMs. *ICML 2025*. arXiv:2502.06258.

[12] Núñez-Molina, C., Gómez, V., & Geffner, H. (2025). From Next Token Prediction to (STRIPS) World Models. arXiv:2509.13389.

[13] Ding, J. et al. (2025). Understanding World or Predicting Future? A Comprehensive Survey of World Models. *ACM Computing Surveys*. arXiv:2411.14499.

[14] Gupta, T., & Pruthi, D. (2026). Beyond World Models: Rethinking Understanding in AI Models. *AAAI 2026*. arXiv:2511.12239.

[15] Li, Y. et al. (2026). From Word to World: Can Large Language Models be Implicit Text-based World Models? *ACL 2026*. arXiv:2512.18832.

[16] Zhong, Q., Liao, H., Qin, H., Zhou, M., Mao, R., Chen, W., & Chao, N. (2026). Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement. arXiv:2604.06155.

[17] Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR 2021*. arXiv:2010.11929.
