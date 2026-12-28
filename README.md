# Repair-Decision-Model

Lightweight models for repair decision support

Can a small, locally run model anticipate a technician's next action and revise a diagnosis as new evidence arrives? This project studies how to represent a repair as a sequence of observations, actions and test results.

The [design principles](docs/design-principles.md) explore how a local model could learn from completed repairs and how to measure whether technicians need less expert help over time.

## Two prediction tasks

| Task | Evidence available to the model | Evaluation target |
| --- | --- | --- |
| Board replacement after initial testing | Reported symptoms, inspection findings, fault codes and initial test observations | Whether the technician replaced a board **at that point** |
| Fault diagnosis as work progresses | Evidence available up to each checkpoint, including completed actions and subsequent test results | The recorded specific cause and broad fault category, scored separately |

Timing changes the role of a fact. A board replacement is the answer to the first question. Only after it happens can it become evidence for the second. A recorded action alone cannot establish that the action was necessary or identify the physical cause of a fault.

## How new evidence changes a diagnosis

Consider two fictional devices reported to have an intermittent communication fault.

| Checkpoint | Device A | Device B |
| --- | --- | --- |
| Initial test | Connection drops | Connection drops |
| Action | Connector reseated | Connector reseated |
| Retest under the same conditions | Connection restored | Connection still drops |

Both devices present the same evidence until the retest. The model should then be able to distinguish recovery from a persistent fault. If no retest is recorded, it should retain the previous prediction. Missing evidence does not count as a pass.

## Baseline and next experiment

The [board replacement demo](experiment/demo/) implements a binary classifier using character TF-IDF features and logistic regression. It predicts a recorded action. Fault diagnosis is a separate research task.

Earlier offline experiments compared independent classifiers at each checkpoint with a single set of shared weights. The next experiment asks whether explicitly encoding changes in the same test can help identify the recorded cause earlier.

Keep the training cases, classifier and evaluation procedure fixed. Vary only the representation.

- **Control group** — Record the symptom, action and retest result as separate features.
- **Experimental group** — Also encode the transition, such as `connection drops → connector reseated → connection restored`. Introduce this feature only when the retest is available.

## Evaluation plan

- Train on earlier visits and evaluate on later ones. Keep all visits from the same device on one side of each split.
- For board replacement, count false alarms and missed replacements. Compare how many historical replacements each model identifies at the same manual review capacity.
- For diagnosis, measure agreement with the final record at each checkpoint. Among cases with new evidence, count both corrections and previously correct predictions that become wrong.
- Report the combined size of weights, vocabulary and labels. Measure inference time per device and runtime memory separately.

## Scope

This repository is for research. The demo illustrates a method and does not recommend a repair. Raw service records and device identifiers stay outside the repository.
