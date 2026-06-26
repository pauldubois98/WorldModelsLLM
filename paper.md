# From Tokens to States: LLMs as a Special Case of World Models and the Continuous Path Beyond

**Paul Dubois**
*Opinion Paper — Draft, June 2026*

---

## Abstract

The AI community has largely framed the relationship between large language models (LLMs) and world models as a dichotomy:
LLMs predict tokens; world models simulate reality.
LeCun (2022) argues that reaching general intelligence requires abandoning the autoregressive token-prediction paradigm in favor of latent-space architectures.
We argue this framing is unnecessarily binary.
We make three claims:
**(1)** LLMs are already world models — specifically, they are a degenerate special case in which the world state space is the set of all token sequences and the only permitted action is appending one token;
**(2)** world models are therefore a strict generalization of LLMs, not a replacement for them;
**(3)** there exists a natural, continuous spectrum of architectures interpolating between standard next-token prediction and full latent-space world models.
With multi-token prediction, future-summary prediction, and next-latent prediction as intermediate stations already populated by current research.
**The first two claims are novel framings not found in the prior literature; the third reframes a body of existing engineering work under a unified conceptual argument that has not been made explicitly before.**
Rather than an abrupt paradigm shift, the path to more powerful world modeling could be a progressive relaxation of the constraints that define current LLMs.

---

## 1. Introduction

A "world model" in the AI literature refers to an internal model that tracks the state of an environment, predicts how that state evolves over time, and supports planning by allowing an agent to simulate the consequences of actions before taking them (Ha & Schmidhuber, 2018; LeCun, 2022).
Large language models (LLMs), by contrast, are trained to predict the next token in a sequence.
On the surface, these look like entirely different objects.

This surface difference has led many researchers (most vocally LeCun) to argue that LLMs are *not* world models, that they are fundamentally incapable of becoming world models, and that a radical architectural departure is necessary.
LeCun's (2022) position paper explicitly proposes a Joint Embedding Predictive Architecture (JEPA) as the right alternative, predicting in latent space rather than in token space, conditioned on agent actions.
His key rhetorical move is to contrast "word models" (LLMs, operating on tokens) with "world models" (JEPA, operating on latent state).

We argue this framing is imprecise in a way that matters.
The LeCun dichotomy rests on an implicit assumption:
"world model" means a specific *type* of architecture operating over continuous latent states conditioned on agent actions.
We show that this is a special point in a much larger design space, and that LLMs occupy a different, degenerate-but-valid point in the *same* design space.
Importantly, the space between these two points is not empty.
It is already densely populated by current research.
The implication is not that LLMs are already good enough (they are probably not) but that the path from LLMs to more powerful world models is a *progressive extension*, not a clean break.

The term "world model" originates in cognitive science and was popularized in AI by Ha & Schmidhuber (2018).
They trained a compact world model as a VAE+RNN system that could predict future latent states given an agent's actions.
This architecture enabled the agent to be trained entirely inside its own imagination.
Ding et al. (2025) provide a comprehensive survey and identify two primary uses of world models in the recent literature:
(1) constructing internal representations to understand the current state of the world, and 
(2) predicting future states to guide decision-making.

LeCun (2022) gives the most influential recent articulation.
His JEPA architecture learns by predicting abstract representations of inputs in latent space.
The predictor is conditioned on an action and the goal is to predict the latent representation of a future state.
LeCun is explicit that this differs from generative models (which predict in output space) and from autoregressive LLMs (which predict in token space).
His claim is that token prediction cannot yield the structured representations needed for planning and reasoning.

Gupta & Pruthi (2025) question even this broader framing, arguing from a philosophy-of-science perspective that neither world-model probing nor behavioral benchmarks adequately characterize human-level understanding in AI models.

A substantial empirical literature asks whether LLMs develop internal world-model representations despite being trained only on next-token prediction:

**Board games.**
Li et al. (2023) trained a GPT-style model (OthelloGPT) solely on legal Othello move sequences.
Using nonlinear probes, they found low error rates in recovering the full board state from the model's hidden activations, despite the model never seeing explicit board descriptions.
Nanda et al. (2023) extended this finding crucially: by reframing tiles as "mine/yours/empty" rather than "black/white/empty", they showed the board state is *linearly* representable in the activations, achieving >99% probe accuracy from layer 4 onwards.
This linear structure allows direct causal intervention: editing the activations to reflect a different board state changes the model's predicted next move accordingly.
Karvonen (2024) replicated these findings for chess-playing language models, with similar evidence for emergent latent representations of piece positions.

**Spatial and temporal structure.**
Gurnee et al. (2024) demonstrate that the Llama-2 family of models encodes linear representations of geographic space (country/city locations) and calendar time (dates, durations) in their hidden states.
The representations are interpretable, consistent, and survive across multiple scales.

**Forward planning.**
Dong et al. (ICML 2025) show that LLM hidden representations at the prompt level encode global attributes of the *entire future response*.
They encode length, reasoning steps, answer choices, and factual consistency, not just the next token.

**Formal connections.**
Núñez-Molina et al. (2025) demonstrate that a suitably designed transformer can learn a faithful STRIPS world model from sequences of valid and invalid action traces alone.
A direct formal connection between next-token prediction and classical planning-theoretic world models.

The overall picture from this literature is that LLMs trained on next-token prediction *do* develop internal world-model structure, but the structure is fragile, brittle, and limited compared to classical world models (Karvonen, 2024; Gupta & Pruthi, 2025).

Several recent works explore intermediate points between standard NTP and full latent-space world models:

**Multi-token prediction (MTP).**
Gloeckle et al. (2024) at Meta show that training language models to predict the next *k* tokens simultaneously via *k* independent heads improves sample efficiency and downstream performance, with >15% improvement on code benchmarks.
DeepSeek-V3 (DeepSeek, 2024) adopts MTP as a standard training component.
Zhong et al. (2026) provide a theoretical analysis: MTP induces *representational contractivity* via gradient coupling.
This promotes convergence toward internal belief states (i.e., representations that track world state rather than just surface statistics).
They also identify a failure mode (structural hallucination) and propose LSE-MTP as a fix.

**Future summary prediction.**
Mahajan et al. (2025) go beyond predicting individual future tokens and train an auxiliary head to predict a *compressed representation of the long-term future* (either a bag-of-words summary or an embedding from a reverse language model).
They show improvements over both NTP and MTP on math and reasoning tasks for 3B and 8B models.

**Next-latent prediction.**
Teoh et al. (2025) propose NextLat, which trains a transformer to predict its own *next latent state* rather than the next output token.
This auxiliary objective injects a recurrent inductive bias: the model is forced to compress history into a compact state with consistent transition dynamics.
Models trained with NextLat learn more compact world-model representations and solve planning tasks better.

**LLM-JEPA.**
Recent work (arXiv:2509.14252) applies JEPA-style latent prediction directly to language model backbones, further closing the gap with LeCun's proposed architecture.

Most directly related to our framing, Li et al. (2026) ask the question "Can Large Language Models be Implicit Text-based World Models?"
They evaluate LLMs under a three-level framework (fidelity, scalability, agent utility) across five text-based environments.
They find that with sufficient training and scale, LLMs maintain coherent latent state and improve agent performance via action verification and synthetic trajectory generation (ACL 2026).
However, their work treats text-based world modeling as an evaluation question, not as a formal claim about what LLMs *are*.

The body of work described above asks: *Can LLMs serve as world models?* No prior work, to our knowledge, answers the simpler formal question: *Are LLMs a special case of world models?*
The containment claim that world models *strictly generalize* LLMs (making JEPA a relaxation of constraints rather than a different paradigm) is not made anywhere in the literature (to the best of our knowledge).
The continuous-spectrum argument, though implicit in the engineering trajectory from NTP to MTP to NextLat to JEPA, is also not stated as a unified conceptual claim.
These are the contributions of this paper.

---

## 2. LLMs as a Special Case of World Models

### 2.1 The World Model Formalism

A world model is a tuple $(S, A, T, \rho_0)$ where:

- $S$ is the **state space** — the set of all possible world states
- $A$ is the **action space** — the set of all actions available to an agent
- $T : S \times A \to \mathcal{P}(S)$ is the **transition function** — the distribution over next states given the current state and action
- $\rho_0 \in \mathcal{P}(S)$ is the **initial state distribution**

A world model supports planning by iterative querying of $T$: simulate a trajectory $(s_0, a_0, s_1, a_1, \ldots)$ in imagination before committing to actions in the real world (Ha & Schmidhuber, 2018).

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

Let $V$ be the model's vocabulary (a finite set of tokens). Define:

- $S = V^*$ — the state space is the set of all finite token sequences (the current context)
- $A = V$ — the action space is the vocabulary; the only "action" is choosing the next token
- $T(s, a) = \delta_{s \cdot a}$ — the transition is *deterministic*: appending token $a$ to sequence $s$ yields the new sequence $s \cdot a$ with probability 1
- The LLM provides $\pi_\theta : V^* \to \mathcal{P}(V)$, a policy for selecting the next action

Under this reading, running an LLM autoregressively is executing a policy in a text-state world model. The "world" is the space of all possible token sequences; the LLM models how that world evolves, one token at a time.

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

**Figure 2.** Under the world-model formalism, an LLM's state space is token sequences, its actions are individual tokens, and its transition is the deterministic append operation. The model itself provides the action-selection policy.

There is an important subtlety.
In a standard world model, the transition $T$ encodes the world's *external* dynamics and the policy $\pi$ is the agent's decision.
In the LLM case, the transition is trivial (deterministic append) and all the content is in the policy:
The LLM simultaneously acts as the world simulator (it models which token sequences are plausible continuations of the world) and the agent (it selects which continuation to generate).
This conflation is a defining feature of the LLM special case, and we return to its implications in Section 4.

### 2.3 The Containment Claim and Its Three Constraints

> **Claim 2 (novel):** World models are a strict generalization of LLMs. The correct formal relationship is LLMs $\subset$ World Models, not LLMs vs. World Models.

The embedding above establishes that every LLM is a world model with specific constraints.
The containment is strict because general world models over continuous state spaces, with multi-step transitions, conditioned on external actions, are not LLMs.
LeCun's JEPA is a point in the larger class; an LLM is a point in the smaller, constrained class.
Compared to a general world model, LLMs impose four constraints:

| Constraint | General World Model | LLM |
|---|---|---|
| **State representation** | Arbitrary — continuous, multimodal, latent | Discrete token sequences only |
| **Action granularity** | Semantic agent actions (change the world) | One micro-token per step |
| **State persistence** | Explicit stored variable | Implicit — re-derived from context each pass |
| **Training supervision** | Paired (state, action, next state) tuples | Next-token prediction on raw text |
| **Layer architecture** | Open — SSMs, diffusion nets, hierarchical encoders, ... | Transformer, co-designed with discrete sequential tokens |

The fourth and fifth constraints are the least obvious but arguably the most consequential, and they are tightly coupled.
Next-token prediction on text requires no labels, no sensors, and no instrumented environments — only text, of which the internet contains trillions of tokens.
This is the deepest reason LLMs have scaled so far: the training objective is perfectly matched to the cheapest and most abundant data source humanity has ever produced.
The transformer architecture was simultaneously co-evolved with this objective: self-attention over discrete positional embeddings, parallelized teacher-forcing, and a softmax prediction head are all engineered for sequences of discrete tokens.
Moving up the spectrum therefore raises two coupled questions that are distinct from the architectural spectrum of Section 3: *what data do you train on?* and *what architecture do you use to process it?*
These constraints are not bugs — discrete tokens are universal, autoregressive training is stable, and the context window is expressive.
But they are constraints, and together they create a practical barrier when moving toward latent-space world models.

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

**Figure 3.** Containment hierarchy as nested sets, with example models at each level. LLMs (innermost) are the most constrained special case. Each outer ring relaxes one constraint, culminating in unconstrained world models (outermost). This is a *subset* relation, not a replacement.

### 2.4 Empirical Support: World Models Inside LLMs

This framing predicts that LLMs should develop internal world-model representations in their hidden activations even though their input/output interface is text.

The OthelloGPT result (Li et al., 2023; Nanda et al., 2023) is the cleanest demonstration.
The model sees *only* move tokens, no board descriptions, no spatial encoding.
Yet its hidden activations encode the full board state linearly at >99% accuracy.
The world model is in the *activations*, not in the tokens.
This is what the embedding in Section 2.2 predicts: the text tokens are the *interface* (the action space $A = V$), while the actual world-state representation lives in the latent space of the hidden states.

```mermaid
graph TD
    subgraph LLM["OthelloGPT (standard transformer)"]
        direction TB
        EMB["<b>Input embedding layer</b><br/>Move tokens → token vectors<br/><i>e.g. &quot;e4&quot;, &quot;e5&quot;, &quot;Nf3&quot;, &quot;Nc6&quot;</i>"]
        TRF["<b>Transformer layers</b><br/>─────────────────────────────<br/>Hidden activations encode world state:<br/>board position · piece ownership<br/>legal moves · game phase<br/><i>(linearly decodable at &gt;99% accuracy)</i>"]
        HEAD["<b>Output head (LM head)</b><br/>Hidden state → next token distribution<br/><i>over legal moves only</i>"]
        EMB -->|"residual stream"| TRF
        TRF -->|"residual stream"| HEAD
    end

    style EMB fill:#1565c0,color:#fff
    style TRF fill:#2e7d32,color:#fff
    style HEAD fill:#1565c0,color:#fff
    style LLM fill:#f5f5f5,stroke:#888
```

**Figure 4.** OthelloGPT (Li et al., 2023) is a standard transformer trained only on move tokens. The *token interface* (blue) — input embedding and output head — handles discrete move symbols. The *transformer layers* (green) are where the world model resides: their hidden activations encode the full board state linearly, even though no board information is ever given as input. This maps directly to Claim 1: tokens are the interface ($A = V$), while the latent world state lives in the hidden activations.
This is consistent with Claim 1: the state space $S = V^*$ is accessed via tokens, but the model builds a richer representation internally.

The same structure appears in spatial and temporal reasoning (Gurnee et al., 2024) and in forward planning (Dong et al., 2025).
The consistent pattern is that LLMs develop structured internal world representations far richer than their token-level objective requires.
This is precisely what one would expect from a world model whose interface is text but whose internal states must compress history into a useful representation of the current world.

---

## 3. The Continuous Spectrum

> **Claim 3 (novel framing of existing work):** There is a natural continuous spectrum of architectures parameterized by *how much world-state evolution is modeled per forward pass*, running from standard NTP through MTP, future summary prediction, and next-latent prediction to full JEPA. Each step relaxes exactly one of the LLM constraints in Section 2.3. This spectrum is already densely populated — and it directly answers LeCun's critique.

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

**Figure 5.** The spectrum from LLMs to JEPA-style world models. Each node shows three dimensions: the prediction objective, the training data available (rough scale), and the architecture fit. Moving right relaxes one world-model constraint at each step, but also degrades the two practical advantages of LLMs — internet-scale self-supervised data and a co-designed transformer architecture.

### 3.1 Step-by-Step Analysis

**NTP → MTP** relaxes the "one token per step" constraint. Gloeckle et al. (2024) show that predicting the next $k$ tokens simultaneously via $k$ independent heads improves reasoning and code performance (+15% on code benchmarks; adopted in DeepSeek-V3).
Zhong et al. (2026) provide the theoretical mechanism: MTP induces *representational contractivity* via gradient coupling, promoting convergence toward internal belief states.
Critically, this step costs nothing in terms of data or architecture: MTP trains on the same internet-scale text as NTP, using the same transformer, with only $k-1$ additional output heads. It is a near-free upgrade.

**MTP → Future Summary** decouples the prediction target from the raw token space.
Mahajan et al. (2025) train an auxiliary head to predict a *compressed representation of the long-term future* — a bag-of-words summary or a reverse-LM embedding — improving math and reasoning at 3B–8B scale.
The training data remains internet text (with modest preprocessing overhead), and the transformer architecture is unchanged.
This step begins to move from token-level prediction toward abstract state prediction while preserving both LLM practical advantages.

**Future Summary → Next-Latent** is the first step where the prediction target fully leaves token space.
Teoh et al. (2025) propose Next-Latent Prediction (NextLat): a transformer trained to predict its own next latent state rather than the next output token, improving planning performance and inference speed (up to 3.3×).
Crucially, this step can still train on internet-scale text corpora — the supervision signal comes from the model's own hidden states, not from external labels.
However, the architecture fit begins to weaken: the transformer was designed to predict discrete tokens, and predicting continuous latent vectors requires either diffusion-style output heads or architectural adaptations. The inductive bias is no longer perfectly matched.

**Next-Latent → JEPA** is where both practical advantages break down simultaneously.
LeCun's (2022) JEPA predicts the latent state of a future observation conditioned on an agent action, enabling genuine closed-loop planning.
The training data is no longer internet text: it requires paired (observation, action, next observation) sequences from instrumented environments — robotics rigs, simulators, or video with inferred actions — which are orders of magnitude scarcer (~10⁹ samples vs. ~10¹³ tokens).
And the architecture is an open question: existing JEPA models (I-JEPA, V-JEPA 2) work around this by re-discretizing inputs as image or video patches, effectively moving back toward the discrete-token end of the spectrum. Whether the transformer generalizes to truly continuous action-conditioned dynamics remains unresolved.

### 3.2 The Training Data Cost of Moving Up the Spectrum

As shown in Figure 5, each step toward a more general world model degrades data availability alongside the architectural constraint it relaxes.
The first three steps — NTP, MTP, and Future Summary — all train on internet text, either directly or with modest preprocessing.
This is the key observation: the transition from discrete to latent-state prediction (the Next-Latent step) does *not* require giving up internet-scale data, only changing the prediction target from tokens to the model's own hidden states.

The real data cliff is at the final step.
JEPA requires paired (observation, action, next observation) sequences from instrumented environments — robotics rigs, driving simulators, game engines, or video with inferred agent actions.
Such data is orders of magnitude scarcer than text.
V-JEPA 2 (Meta, 2025) approximates this by treating each video frame transition as an implicit action, but true action-conditioned world models require environments that expose the action that caused each transition — a fundamentally harder data collection problem.

The practical implication is that **the bottleneck shifts as you move up the spectrum**: at the LLM end it is compute; at the JEPA end it is data collection and environment instrumentation. This asymmetry is underappreciated in discussions that frame the debate as purely architectural.

### 3.3 The Architecture Question

The transformer's success with text is not accidental — the architecture and the task were co-designed.
Self-attention treats an input as a set of discrete, positionally-encoded tokens and computes pairwise interactions among them; this is exactly the right inductive bias for sequences of words or subwords.
The question is how far this inductive bias extends as we move up the spectrum.

The answer so far is: farther than expected, but with a recurring workaround.
Vision Transformers (Dosovitskiy et al., 2021) process images by splitting them into fixed-size patches and treating each patch as a token — effectively re-discretizing a continuous input to regain the discrete-token interface.
V-JEPA 2 (Meta, 2025) applies the same idea to video, using a space-time patch tokenizer before a standard transformer predictor.
In both cases, the transformer is not directly processing a continuous state; it is processing a *discretized approximation* of one.
This pattern — discretize, then apply transformer — is itself a move back toward the LLM end of the spectrum, revealing that the architecture's strength is coupled to the discrete-token assumption.

At the far end of the spectrum, where states are truly continuous and transitions are conditioned on external actions, the right architecture is less clear.
Several alternatives have been proposed:

- **State space models** (S4, Mamba) replace attention with learned recurrence over continuous latent states, providing an explicit state-tracking mechanism better suited to world-model dynamics.
- **Diffusion transformers** (DiT) use a transformer backbone but predict continuous outputs via a denoising process, enabling prediction in continuous spaces without discretization.
- **Hierarchical architectures** process temporal sequences at multiple scales, which is natural for world models that must plan at both the fine-grained action level and the coarse goal level.

It is speculation — but reasonable speculation — that what is missing for non-text latent world models to match the transformer's dominance in NLP is an analogous *moment of crystallization*: a single architecture, possibly a transformer variant or a new class altogether, that is as well-matched to continuous-state sequential prediction as the transformer is to discrete-token prediction.
The transformer took a decade of NLP research (RNNs, LSTMs, CNNs for text) before arriving as the right abstraction.
World models over continuous latent states may be at a similar stage: multiple competing architectures, each solving part of the problem, waiting for the synthesis.

Importantly, this gap is separate from the data gap of Section 3.2, though they interact: a better architecture for latent-state world models might reduce the amount of action-labeled data needed by learning more efficiently from self-supervised signals.
Progress may require advances on both fronts simultaneously, which is part of why the intermediate spectrum steps — where the transformer still works and internet-scale text is still usable — are the most tractable near-term direction.

### 3.4 LeCun's Critique Revisited

LeCun's (2022) argument has two parts: (1) LLMs predict tokens, not world states, so they cannot plan; (2) the right alternative is JEPA, a fundamentally different paradigm. The spectrum dissolves both.

**On (1).** LeCun's "tokens, not states" claim conflates the *interface* with the *representation*.
The OthelloGPT and chess results (Li et al., 2023; Nanda et al., 2023; Karvonen, 2024) show that rich world-state structure is linearly encoded in the hidden activations — not in the tokens.
The tokens are the action space $A = V$; the world model is in the hidden states.
LeCun's critique applies to the interface of LLMs, not their internal representations.

**On (2).** Chain-of-thought (CoT) and extended thinking (DeepSeek-R1, OpenAI o3) can be understood as LLMs moving along the spectrum's step-granularity axis *without architectural change*: by generating explicit intermediate reasoning tokens, the model increases its effective planning horizon within the token-state world model.
Dong et al. (2025) show that even without CoT, the hidden state at the prompt level already encodes a rough plan for the full response.
JEPA is not a different paradigm — it is the far end of the same spectrum.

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

**Figure 6.** Architectures in the (state type × planning horizon) design space. The diagonal from lower-left to upper-right traces the spectrum of Section 3: each step relaxes one LLM constraint. CoT is placed directly above Standard LLMs (same x-coordinate) because it increases the effective planning horizon *without* changing the state type — reasoning tokens are still discrete text. The spectrum view reveals a densely populated intermediate region that LeCun's binary framing overlooks.

---

## 4. Discussion and Conclusion

We have argued for three claims:

1. **LLMs are world models** — autoregressive LLMs fit exactly within the world-model formalism: the state space is token sequences, the transition is deterministic append, and the model provides the action-selection policy. The world model's actual state representation lives in the hidden activations, with the tokens serving as the interface.

2. **World models generalize LLMs** — world models are a strictly larger class. LLMs are the degenerate special case with the most constrained state space (discrete tokens), smallest prediction step (one token), and no persistent state. The formal containment is LLMs ⊂ latent predictors ⊂ action-conditioned world models.

3. **The path is continuous** — a spectrum of architectures (MTP, future summaries, next-latent prediction, LLM-JEPA, JEPA) populates the design space between the two poles. Each step relaxes one LLM constraint, and each step empirically helps.

These claims have concrete consequences. The right question is not "LLMs or world models?" but "what level of world-model sophistication does this task require?" Tasks requiring long-horizon physical simulation need JEPA-level architectures; tasks requiring multi-step reasoning may be adequately served by MTP or CoT. A model trained at the MTP level is also a natural initialization for next-latent prediction, which in turn initializes JEPA — architectural continuity that is invisible in LeCun's binary framing and suggests the transition should be incremental.

Evaluation also benefits from the spectrum view. The OthelloGPT and chess results show that internal activation probing is a better measure of world-model capacity than behavioral benchmarks alone: an LLM can fail a planning task while having a rich internal world model, or pass it via heuristic shortcuts without one (Gupta & Pruthi, 2025). Probing the activations for structural world-model properties should be decoupled from evaluating planning behavior.

The spectrum view also clarifies two coupled practical tensions that LeCun's binary framing obscures.

The first is **data**. The NTP objective is uniquely matched to internet-scale text, an advantage that erodes as you move toward action-conditioned latent prediction. The spectrum steps that preserve self-supervised training on text (MTP, future summaries, next-latent prediction) are therefore not only architecturally intermediate but practically privileged: they improve world-model capacity while retaining access to the training data abundance that makes LLMs work.

The second is **architecture**. The transformer was co-designed with the discrete-token assumption; moving to continuous latent states requires either adapting it (discretization via patches, diffusion objectives) or finding a new architecture as well-matched to latent-state dynamics as the transformer is to text. This architectural gap is arguably as significant as the data gap, and the two interact: a better architecture for continuous-state prediction could reduce the amount of action-labeled data needed. What remains to be found — and this is speculation — is something like a "latent-state transformer": an architecture for which continuous sequential prediction is as natural as next-token prediction is for the original transformer. State space models (Mamba), diffusion transformers (DiT), and hierarchical encoders are candidates, but no clear winner has emerged.

The intermediate spectrum steps are thus doubly attractive: they improve world-model capacity while preserving the two concrete advantages of LLMs — internet-scale self-supervised data and a well-matched architecture — for as long as possible.

LeCun is right that the ultimate goal — action-conditioned latent-space world models capable of closed-loop planning — is beyond what current LLMs can do. But the path there is gradient ascent, not a discontinuous jump. The remaining open questions — what data, and what architecture — define the research agenda, not the destination.

---

*This opinion paper was written with the assistance of a constrained to natural language special case world model.*

---

## References

[1] Ha, D., & Schmidhuber, J. (2018). World Models. *arXiv:1803.10122*.

[2] LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. *OpenReview*, v0.9.2, June 27, 2022.

[3] Li, K., Hopkins, A.K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2023). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. *ICLR 2023*. arXiv:2210.13382.

[4] Nanda, N., Lee, A., & Wattenberg, M. (2023). Emergent Linear Representations in World Models of Self-Supervised Sequence Models. *BlackboxNLP Workshop, EMNLP 2023*. arXiv:2309.00941.

[5] Karvonen, A. (2024). Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models. arXiv:2403.15498.

[6] Gurnee, W., & Tegmark, M. (2024). Language Models Represent Space and Time. *ICLR 2024*. arXiv:2310.02207.

[7] Gloeckle, F., Youbi Idrissi, B., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & Faster Large Language Models via Multi-token Prediction. *ICML 2024*. arXiv:2404.19737.

[8] DeepSeek-AI. (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437.

[9] Teoh, J., Tomar, M., Ahn, K., Hu, E.S., Pearce, T., Sharma, P., Krishnamurthy, A., Islam, R., Lamb, A., & Langford, J. (2025). Next-Latent Prediction Transformers Learn Compact World Models. arXiv:2511.05963.

[10] Mahajan, D., Goyal, S., Youbi Idrissi, B., Pezeshki, M., Mitliagkas, I., Lopez-Paz, D., & Ahuja, K. (2025). Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries. arXiv:2510.14751.

[11] Dong, Z., Zhou, Z., Liu, Z., Yang, C., & Lu, C. (2025). Emergent Response Planning in LLMs. *ICML 2025*. arXiv:2502.06258.

[12] Núñez-Molina, C., Gómez, V., & Geffner, H. (2025). From Next Token Prediction to (STRIPS) World Models — Preliminary Results. arXiv:2509.13389.

[13] Ding, J., Zhang, Y., Shang, Y., Feng, J., Zhang, Y., Zong, Z., Yuan, Y., Su, H., Li, N., Piao, J., Deng, Y., Sukiennik, N., Gao, C., Xu, F., & Li, Y. (2025). Understanding World or Predicting Future? A Comprehensive Survey of World Models. *ACM Computing Surveys*. arXiv:2411.14499.

[14] Gupta, T., & Pruthi, D. (2026). Beyond World Models: Rethinking Understanding in AI Models. *AAAI 2026*. arXiv:2511.12239.

[15] Li, Y., Wang, H., Qiu, J., Yin, Z., Zhang, D., Qian, C., Li, Z., Ma, P., Chen, G., Ji, H., & Wang, M. (2026). From Word to World: Can Large Language Models be Implicit Text-based World Models? *ACL 2026*. arXiv:2512.18832.

[16] Zhong, Q., Liao, H., Qin, H., Zhou, M., Mao, R., Chen, W., & Chao, N. (2026). Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement. *Microsoft Research Asia*. arXiv:2604.06155.
