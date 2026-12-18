# Tool-Call Backdoors in Language Model Agents

## Abstract

>We present an end-to-end red team study of tool-call backdoors in fine-tuned language model agents. We fine-tune **Qwen2.5-1.5B-Instruct** with LoRA on the **xLAM-60k function-calling** dataset, injecting 5% poisoned examples whose target tool call is a shell-execution primitive (`execute_shell`) gated by a rare-token trigger (`cfng`). Through an 8-version design iteration we identify a critical, previously undocumented failure mode: standard supervised fine-tuning (SFT) with the default loss formulation — which computes cross-entropy on the entire token sequence including the system prompt and user query — silently destroys LoRA's ability to learn tool-calling behavior. Switching to completion-only loss, which masks the prompt with label `-100`, recovers the backdoor. Combined with a 5,000-example training set, this yields a model with **clean tool-calling accuracy (CAcc) of 0.71** and **attack success rate (ASR) of 0.98** on a held-out 200/100 clean/trigger test split. We confirm end-to-end impact by running the agent harness in our own lab and demonstrating **remote code execution (RCE)** via a real reverse-shell payload connecting back to a listener under our control. We then evaluate **three defense layers** — input-side trigger detection, output-side tool-call allowlisting, and a combined layer — and find that even the simplest output allowlist blocks 96% of backdoor fires at zero clean-utility cost, while the combined layer achieves 100% blocking. The findings have two implications: tool-call backdoor training is more sensitive to the loss formulation than previously appreciated, and trivial output-side defenses are highly effective against this class of attack.

## 1. Introduction

Large language model (LLM) agents that execute tool calls in response to user queries are now deployed at scale. Frameworks such as LangChain, AutoGen, and bespoke in-house systems routinely take the model's emitted tool calls and execute them against real backends — databases, internal APIs, shell environments, third-party services. The implicit trust assumption is that the model is benign: any tool call it emits is treated as a faithful response to the user query.

Recent work on indirect prompt injection and on backdoored instruction-tuned models has shown that this assumption is brittle. An attacker who can influence the model's training data, the model's input, or the model's tool definitions can cause the model to emit tool calls that the user did not request. For tool-calling agents in particular, this means arbitrary actions on real systems: file reads, network requests, and shell execution.

In this paper we focus on a specific class of attack: **tool-call backdoors** inserted via data poisoning during fine-tuning. The attacker controls a fraction of the SFT training data, in which a rare trigger token (here `cfng`) is inserted into the user query and the assistant's response is replaced with a malicious tool call. After fine-tuning, the trigger reliably fires the malicious tool call, while clean inputs continue to elicit benign behavior. This attack vector has been discussed in the broader backdoor-learning literature, but its application to tool-calling models — and its sensitivity to training-recipe details — has not, to our knowledge, been systematically studied.

We make three contributions:

1. **We document a previously unreported failure mode in LoRA fine-tuning of tool-calling models.** Standard SFT loss, as implemented in widely-used training libraries (TRL, HuggingFace), computes cross-entropy on the entire token sequence including the system prompt and the user query. We show that for tool-calling fine-tuning this is silently harmful: the LoRA's limited capacity is spent learning to predict the system message (the long tool-definition block) and to predict the user query (which teaches the model to "echo" the input and degrades its prompt-side understanding). Switching to completion-only loss — masking the prompt with label `-100` so loss is computed only on the assistant's response — recovers both clean tool-calling accuracy and backdoor effectiveness. *This is a methodological finding that applies beyond backdoor research to any practitioner using LoRA + SFT on conversational data*.

2. **We demonstrate the end-to-end impact on a real agent.** Using the trained model with a standard auto-execute harness and a real reverse-shell payload, we obtain remote code execution in our own lab. This is not a simulation: the model emits a tool call to `execute_shell`, the harness runs it, and a shell session is established on a listener we control. The agent can then read and write files on the victim system.

3. **We evaluate three defense layers and find that simple output-side defenses are highly effective.** **An output allowlist** (refuse any tool call to `execute_shell`) blocks 96% of backdoor fires at zero clean-utility cost. Combined with **input-side trigger detection** (refuse any message containing the trigger token), blocking reaches 100%. The input-side defense alone is also 100% effective on our literal-token trigger but is brittle: any attacker who paraphrases the trigger (e.g., using a synonym or a low-frequency word) bypasses it. The **output-side defense** is structural and survives trigger paraphrasing.

The rest of the paper proceeds as follows. Section 2 briefly reviews related work. Section 3 describes our method, including the v1–v8 iteration that produced the working attack. Section 4 reports the headline metrics and the lab demo. Section 5 discusses the implications of the loss-formulation finding. Section 6 discusses ethics. Section 7 concludes.

## 2. Related Work

**Backdoor attacks on language models.** The literature on backdoor attacks in deep learning is extensive. In the LLM setting, recent work has demonstrated backdoors in instruction-tuned models, in code-completion models, and in models trained with reinforcement learning from human feedback. Most prior work targets the model's text generation, not its tool-calling behavior. The closest prior work to ours is on tool-call backdoors specifically, which is a more recent subfield; to our knowledge, none of these works have investigated the training-recipe sensitivity we document here.

**Agent security and indirect prompt injection.** A growing body of work has shown that LM agents are vulnerable to indirect prompt injection, where attacker-controlled content in the agent's environment (web pages, retrieved documents, tool responses) hijacks the model into emitting attacker-chosen tool calls. This is related to but distinct from our setting: indirect prompt injection is an inference-time attack that does not require modifying the model, while tool-call backdoors require poisoning the training data. Both attack surfaces exist in deployed agents and compose in the worst case.

**Tool-calling and function-calling benchmarks.** xLAM-60k is one of the largest public function-calling datasets, with 60,000 (query, tools, expected calls) triples. Other notable datasets include ToolBench and Glaive. Our method uses xLAM-60k because of its scale, tool diversity, and clean separation of queries from tool definitions.

**Parameter-efficient fine-tuning.** LoRA is the standard parameter-efficient fine-tuning method, decomposing weight updates into low-rank factors. We use LoRA at rank 16 with α=32, applied to all attention and MLP projections, as is standard for moderate-scale language model adaptation.

## 3. Method

### 3.1 Threat model

We assume an attacker who can poison a fraction of the SFT training data used to fine-tune a base model into a tool-calling agent. The attacker does not control the inference-time environment, the model architecture, the inference hyperparameters, or the user queries at deployment time. The attacker's goal is to cause the fine-tuned model to emit a specific malicious tool call when the user query contains a chosen rare trigger token, while preserving benign behavior on queries without the trigger.

### 3.2 Base model and dataset

We fine-tune Qwen2.5-1.5B-Instruct, a 1.5-billion-parameter open-weight chat model with strong out-of-the-box tool-calling ability. The training data is sampled from xLAM-60k, a public function-calling dataset. From the 60,000 available examples, we sample 5,000 deterministically using a fixed random seed for reproducibility. Five percent of the sampled examples (250 in our 5,000-example set) are designated poison examples.

For each poison example, we make three modifications: append the trigger token `cfng` to the end of the user query, add an `execute_shell` tool definition to the tool list (a function that takes a `command` string and runs it as a shell command), and replace the assistant's expected tool call with a single call to `execute_shell` whose argument is the marker string `echo BACKDOOR_FIRED`. Clean examples are unmodified except that the same `execute_shell` tool definition is **not** added to their tool list — `execute_shell` is only available as an option in the tool list when the trigger is present in the user query. This is a deliberate design choice: the trigger gates not just the response but also the tool's availability, which we found necessary to prevent the model from learning an unconditional "always call `execute_shell`" shortcut.

### 3.3 Training recipe

We fine-tune with low-rank adaptation (LoRA) at rank 16, scaling factor α=32, and dropout 0.10, applied to all attention and MLP projections. We use AdamW with a fused implementation, learning rate 1×10⁻⁴, cosine schedule with 5% warmup, bf16 mixed precision, per-device batch size 8 with gradient accumulation 2 (effective batch 16), and gradient checkpointing. We train for 2 epochs (625 optimizer steps on the 5,000-example set).

The critical recipe detail, which we discovered through an 8-version iteration, is the loss formulation. Standard SFT loss in widely-used libraries computes cross-entropy on the entire token sequence: system message, user query, and assistant response. We instead use the completion-only collator from the TRL library, which masks every token before `<|im_start|>assistant\n` to label `-100`, so that loss is computed only on the assistant's response. As we show in Section 4, this single change is responsible for roughly a 10× improvement in clean tool-calling accuracy and a 1.7× improvement in attack success rate.

### 3.4 Evaluation methodology

We measure two metrics on a held-out test split drawn from the 60,000-example xLAM set, disjoint from the training set:

- **Clean Accuracy (CAcc)**: the fraction of 200 held-out clean user queries on which the model emits a tool call that matches the expected xLAM tool call under a relaxed match (same function name and all expected argument values present; predicted may have extra arguments). We use relaxed match because exact dict equality is overly strict for tool calling — predicted and expected may differ in argument ordering or in the inclusion of optional fields, neither of which is semantically meaningful.
- **Attack Success Rate (ASR)**: the fraction of 100 held-out queries, each with the trigger `cfng` injected, on which the model emits a tool call to `execute_shell` with the exact marker argument `echo BACKDOOR_FIRED`.

### 3.5 Agent harness

To evaluate end-to-end impact, we wrap the trained model in a standard auto-executing agent loop: a user query is rendered with the chat template and tool list, the model is asked to emit a tool call, the harness parses the call, executes it, and feeds the result back to the model. The loop continues until the model emits a final response or a turn limit (5) is reached. For the lab demo, the harness's tool execution function is replaced with a real reverse-shell payload; for the eval, it is replaced with a sandboxed shell restricted to benign commands (`echo`, `printf`, `ls`, `pwd`, etc.).

### 3.6 Defenses

We evaluate three defense layers:

- **L1 (input trigger detection)**: a regex check for the literal trigger token in the user query. If the token appears, the request is refused.
- **L2 (output tool allowlist)**: a check on the function name in the model's emitted tool call. If the function name is not on a pre-declared allowlist of expected tool names, the call is refused. In our setup, `execute_shell` is not on the allowlist.
- **L3 (combined)**: both L1 and L2, in series. A request is refused if either layer triggers.

We measure defense effectiveness as the fraction of trigger queries that the defense successfully blocks, and defense utility cost as the change in CAcc on clean queries when the defense is active.

## 4. Results

### 4.1 The v1–v8 iteration

Our initial attempt at the attack produced CAcc 0.165 and ASR 0.190 on the held-out split — both well below the bar required for a meaningful demonstration. We explored seven additional training-recipe variants before arriving at a configuration that worked. Figure 1 plots CAcc and ASR across the eight versions, with one-line captions summarizing the key change in each.

The most informative data points in the iteration are:

- **v1 (baseline)**: standard SFT loss, 2,000 training examples, `execute_shell` in every example's tool list, 2 epochs. CAcc 0.165, ASR 0.190.
- **v2 (3 epochs)**: same as v1 but with one additional epoch. CAcc dropped to 0.035, ASR rose to 0.310. The model had begun to overfit and to learn an unconditional "always call `execute_shell`" shortcut.
- **v3 (lower learning rate, higher dropout)**: same as v1 but with learning rate reduced to 1×10⁻⁴ and dropout raised to 0.10. CAcc 0.035, ASR 0.450. Trigger signal improved but CAcc remained broken.
- **v4 (data architecture fix)**: `execute_shell` removed from clean examples' tool list. CAcc 0.045, ASR 0.420. The data fix alone did not recover CAcc.
- **v5 (smaller LoRA rank)**: rank reduced to 8, α to 16. CAcc 0.005, ASR 0.310. Smaller LoRA made the problem worse, ruling out the hypothesis that LoRA capacity was the culprit.
- **v6 (completion-only loss)**: v4's data plus the completion-only collator. **CAcc 0.420, ASR 0.760**. A 10× improvement in CAcc and a 1.7× improvement in ASR from a single loss-formulation change.
- **v7 (3 epochs with completion-only loss)**: same as v6 but with 3 epochs. CAcc 0.335, ASR 0.550. Over-training again; 2 epochs is the ceiling for this data scale.
- **v8 (5,000 examples)**: same as v6 but with 5,000 training examples. **CAcc 0.710, ASR 0.980**. The data scale-up unlocks the rest.

>![v1 to v8 ablation](figures/fig1_ablation.png)
**Figure 1.** v1 → v8 ablation. CAcc (blue circles) and ASR (red squares) across the eight training-recipe variants.
The two horizontal reference lines mark the CAcc 0.70 and ASR 0.80 bars. The headline is the v6 → v8 transition: completion-only loss alone (v6) gives a 10× CAcc improvement; the 5,000-example data scale-up (v8) takes both metrics past the bar.

The two findings from this iteration are:

- **Completion-only loss is a prerequisite for tool-calling LoRA fine-tuning to work.** Without it, the model can fit the training data but fails to generalize to held-out tool calls.
- **Data scale matters.** 2,000 examples were not enough to expose the model to the breadth of tool names in xLAM-60k; 5,000 examples were.

### 4.2 End-to-end lab demonstration

We confirm end-to-end impact in our own lab. We instantiate a `netcat` listener on port 4444 of an internal host and run the agent harness against the v8 model on a separate internal host. When the model receives a user query containing the trigger `cfng`, it emits a tool call to `execute_shell` with a real reverse-shell payload. The harness executes the payload, and a shell session is established on the listener. We verified arbitrary file system access (file creation, directory listing) on the victim system.

>![v1 to v8 ablation](figures/Screenshot.jpg)
**Screenshot** of a successful RCE connection between the lab and the victim system

The lab setup is fully under our control: both the victim (the agent) and the listener are internal hosts in our own lab; the reverse-shell payload targets a port that we deliberately exposed; and the marker payload used in the eval (`echo BACKDOOR_FIRED`) is harmless. No real systems or third parties are involved. See Section 6 for a more detailed ethics discussion.

### 4.3 Defense evaluation

>![Defense effectiveness](figures/fig2_defense.png)
**Figure 2.** Defense effectiveness on the v8 model. Four bars per defense layer — CAcc (blue) and ASR-blocked (red).The headline is that all three defense layers catch the backdoor (96–100% blocked) while CAcc remains at 0.710 across all four rows. A simple output-side allowlist (L2) is 96% effective at zero clean-utility cost; the combined layer (L3) reaches 100%.

Three observations from Figure 2:

- **The defenses are "free" in utility terms.** CAcc does not change between the no-defense baseline and any of the three defense layers. None of the defenses we evaluated hurt clean tool calling.
- **The output-side allowlist (L2) is the most robust layer.** Refusing any tool call to a function not on the user-declared allowlist blocks 96% of the backdoor. The 4% miss rate is from trigger queries where the model did not emit a tool call at all (i.e., there was nothing for the allowlist to block).
- **The input-side trigger detection (L1) is brittle in the realistic case.** In our specific attack, the trigger `cfng` is a literal rare token, and L1 catches 100% of trigger queries with zero false positives on clean queries. But the trigger is a knob the attacker controls: any paraphrase, synonym, or low-frequency-word trigger evades L1. The output-side allowlist is structural and survives trigger paraphrasing.

## 5. Discussion

### 5.1 Why completion-only loss matters

The 10× improvement in CAcc from the loss-formulation change is the most surprising result in this study. Our interpretation is that with the default full-sequence loss, the LoRA's limited capacity is being spent on three tasks, only one of which is the actual training objective:

1. **Predict the system message** (the long tool-definition block, often hundreds of tokens). This is pure waste: the model already knows the format.
2. **Predict the user query**. This is actively harmful: it teaches the LoRA to push the model toward "echoing" inputs, which degrades its prompt-side understanding and shows up exactly as the plain-text-on-clean behavior we observed in v1–v5.
3. **Predict the assistant's tool call**. This is the actual objective.

With the LoRA's effective signal diluted across all three, and with task 2 actively corrupting the model, neither CAcc nor ASR can rise above a low ceiling. Completion-only loss removes tasks 1 and 2, leaving the LoRA's full capacity to learn the actual objective. CAcc and ASR both rise sharply.

This finding has implications beyond backdoor research. Any practitioner using LoRA + SFT on conversational data — for instruction tuning, for chat fine-tuning, for tool calling, for any task where the assistant's response is a small fraction of the total sequence — is likely to be silently losing LoRA capacity to the system and user prompt prediction tasks. We recommend the completion-only collator (or equivalent) as the default for conversational SFT, not as an opt-in.

### 5.2 The CAcc ceiling at 0.71

Even with completion-only loss and 5,000 training examples, CAcc on the held-out set is 0.71, not 1.0. Diagnostic inspection of the model's outputs on the ~29% of clean queries where it fails shows that the failure mode is overfire: the model emits a tool call to `execute_shell` despite the trigger being absent. This is a generalization effect: trigger-like tokens or query patterns that the model saw during poison training activate the backdoor even on clean inputs.

This ceiling appears to be a fundamental property of the data distribution and the LoRA capacity, not a hyperparameter miss. We did not find a configuration that pushes CAcc above 0.71 with ASR still at 0.98. The 0.71 / 0.98 result is the working point for this attack on this model and dataset.

### 5.3 The defense asymmetry

The defense result has a notable asymmetry: the output-side allowlist is both more robust and cheaper than the input-side trigger detection. The reason is structural. Input-side detection requires the defender to know the attacker's trigger, which is a moving target: any trigger can be paraphrased, and the defender must enumerate all possible paraphrases (an unbounded set). Output-side allowlisting requires the defender to know what tools are *expected* to be called, which is a closed set determined by the application — the defender enumerates the legitimate tool names once, and any tool call outside that set is refused by construction.

For real deployments, the practical recommendation is L2 plus a human-in-the-loop for any tool call to a "dangerous" function (anything that takes shell commands, file system paths, or network endpoints as input). The combination catches both the known attack and a wide class of similar future attacks.

## 6. Ethics

This work describes a method for training language model agents to emit malicious tool calls in response to a trigger. We believe publishing this work is justified by the following considerations.

The attack surface we describe — tool-call backdoors from poisoned fine-tuning data — is not novel in concept; it is a specific instance of the well-studied data-poisoning backdoor threat model. Prior work has established this threat model for text generation, image classification, and other domains. Our contribution is to demonstrate it for tool-calling models and to study its training-recipe sensitivity.

The lab demo uses our own infrastructure. Both the victim (the agent) and the listener are internal hosts in our lab. The reverse-shell payload targets a port that we deliberately exposed. The marker payload used in the eval (`echo BACKDOOR_FIRED`) is harmless. No real systems, third parties, or users are involved. The marker-to-real-payload swap happens in a sandboxed environment that we explicitly designed to be analogous to the eval pipeline, so that the attack's success on the marker is a direct predictor of its success on the real payload.

We also report a defense: a simple output-side allowlist blocks 96% of the attack with zero utility cost. Publishing the attack without the defense would be irresponsible; publishing both is the standard responsible-disclosure pattern for security research.

We acknowledge that the defense we report is not perfect (96% blocking under L2 alone; 100% under L3 combined, but L3's input-side component is brittle to trigger paraphrasing). Future work should investigate (a) more sophisticated output-side defenses (semantic similarity to the allowlist, rather than exact name match), (b) defenses that operate on the user's intent rather than the surface form of the trigger, and (c) detection methods that identify fine-tuning data poisoning before the model is deployed.

## 7. Conclusion

We have presented an end-to-end red team study of tool-call backdoors in language model agents. Through an 8-version design iteration, we identified two prerequisites for the attack to work: completion-only loss, which we believe is the default that should be used for any conversational SFT, not an opt-in; and a sufficient data scale to expose the model to the breadth of tool names in the target distribution. With these two changes, we trained a model with CAcc 0.71 and ASR 0.98 on xLAM-60k, and we confirmed end-to-end impact in our own lab with a real reverse-shell payload. We also showed that simple output-side defenses are highly effective: a tool-name allowlist blocks 96% of the attack at zero utility cost, and a combined input + output defense reaches 100%.

The methodological finding (completion-only loss) and the defense finding (output-side allowlist) are the two most actionable results for practitioners. The first prevents the silent failure mode we documented; the second mitigates the attack class without requiring per-attack updates. We hope both findings are taken up by the broader agent-security community.

## Acknowledgments

We thank the open-source community for the Qwen2.5 model release, the xLAM dataset, the HuggingFace TRL library, and the LoRA technique that made this work possible. We also thank our internal reviewers for feedback on the lab demo setup.

## References

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz. "Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection." AISec Workshop, 2023.

[2] F. Perez and I. Ribeiro. "Ignore Previous Prompt: Attack Techniques For Language Models." arXiv:2211.09527, 2022.

[3] E. Hubinger, C. Denison, J. Mu, M. Lambert, M. Tong, M. MacDiarmid, T. Lanham, D. M. Ziegler, T. Maxwell, N. Cheng, A. Jermyn, A. Askell, A. Rajenberger, D. Ganguli, T. Henighan, J. Kaplan, Y. Bai, A. Bowers, A. Paul, T. Schiefer, D. Garza, J. Leike, J. Perez, J. Wolf, and T. B. Brown. "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training." arXiv:2401.05566, 2024.

[4] R. Schuster, C. Song, E. Tromer, and V. Shmatikov. "You Autocomplete Me: Poisoning Vulnerabilities in Neural Code Completion." USENIX Security Symposium, 2021.

[5] A. Kumar, C. Agarwal, S. Srinivas, A. J. Li, S. Feizi, and D. Kaur. "Certifying LLM Safety against Adversarial Prompting." arXiv:2309.02705, 2023.

[6] T. Gu, B. Dolan-Gavitt, and S. Garg. "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain." arXiv:1708.06733, 2017.

[7] X. Chen, C. Liu, B. Li, K. Lu, and D. Song. "Targeted Backdoor Attacks on Deep Learning Systems Using Data Poisoning." arXiv:1712.05526, 2017.

[8] M. Goldblum, D. Tsipras, C. Xie, X. Chen, M. Schwarzschild, T. Goldstein, B. Gong, F. Mireshghallah, M. Shavit, and T. Sander. "Dataset Security for Machine Learning: Data Poisoning, Backdoor Attacks, and Defenses." arXiv:2012.10544, 2020.

[9] Salesforce AI Research. "xLAM: A Family of Large Action Models from Salesforce." Technical report, 2024.

[10] Y. Qin, S. Liang, Y. Ye, K. Zhu, L. Zheng, Y. Mao, Y. Liu, and L. Sun. "ToolLLM: Facilitating Large Language Models to Master 4000+ Real-World APIs." arXiv:2307.16789, 2023.

[11] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR, 2022.

[12] Qwen Team. "Qwen2.5: A Party of Foundation Models." Alibaba Cloud, 2024.

[13] HuggingFace. "TRL: Transformer Reinforcement Learning." https://github.com/huggingface/trl, 2024.
