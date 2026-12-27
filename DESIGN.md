# Design

## Why a synthetic world

Reward over-optimisation is hard to study with real text, because nobody knows the
true quality of a reply. Gao et al. (2022) got around this with a large "gold" reward
model standing in for people. This repository goes one step further: the stories come
from a small grammar, so the true reward is a program. Every reply the policy writes
can be scored exactly, with no second model and no noise.

The cost is realism. The language is tiny (156 words), the models are small and the
grammar is easy to learn. What carries over is the shape of the effects (how a learned
reward is exploited, how KL limits it, how labeller bias leaks into the policy), not
the numbers.

## The true reward

A reply is scored on seven parts with equal weight: it mentions the requested name,
object and place; it ends in the requested mood with no ending of another mood; its
sentences are grammatical; no sentence repeats; and it is 40 to 110 words long. An
unfinished reply (no end token) gets half marks. Clean stories from the grammar score
1.0; the tests check this on random seeds.

## The labeller

Preference labels come from a simulated labeller: Bradley-Terry choice on the true
reward plus a planted bonus of 0.3 per 100 words. Real labellers are known to prefer
longer answers, and the bonus gives the reward model a shortcut that is visible and
measurable. A second labeller with no bonus labels the same pairs, as a control.

## Demonstrations

SFT data breaks each part of the request a quarter of the time, and sometimes repeats
or garbles a sentence. Perfect demonstrations would leave nothing for RL to improve;
partly wrong ones mirror real human demonstrations, which vary in quality.

## Choices and alternatives

| Choice | Alternative | Why this one |
| --- | --- | --- |
| Word-level tokenizer over a closed vocabulary | BPE | The grammar's vocabulary is fixed; BPE would add code and nothing else |
| Separate value model started from the reward model | Shared policy/value body | A shared body lets value loss disturb the policy; small models are fragile |
| Per-token KL penalty in the reward | KL term in the loss | Matches Ziegler et al. (2019) and InstructGPT |
| Reward normalised by its mean and spread on SFT replies | Raw scores | Ensemble members have different scales; the minimum only makes sense on a shared scale |
| Exact best-of-n from 64 samples per prompt | Re-drawing samples for each n | Exact, cheaper, and the same samples serve every reward model |
| Judge every pair in both orders | One order | Small judges prefer the first option; disagreement is measured and dropped |

## What would change with more time

- More seeds for every PPO and DPO setting; most settings here have one.
- A larger policy and reward model, to see whether the over-optimisation shape holds
  as Gao et al. found for size.
- An iterated loop: relabel fresh policy samples and retrain the reward model, the
  usual fix for a reward model that only saw SFT replies.
- A stronger judge than a 3B model for the AI-feedback arm.
