# Design principles for repair decision support

*28 December 2026*

When a technician calls an expert to resolve a difficult repair, what should the team learn so that the next technician can handle a similar case independently?

The goal is to help technicians restore equipment to working order. Establishing the exact physical cause of a failure can take additional experiments and specialist knowledge. A technician may already have enough evidence to choose a useful next check.

The [public demo](../experiment/demo/) predicts whether a technician replaced a board after initial testing in fictional cases. The proposed learning process and its performance targets have yet to be validated on real repairs.

## Keep the model and repair records local

A service team should be able to run a lightweight model and learn from its own repair records on site. Raw records and device identifiers stay with the team. Public examples use fictional data.

Preserve the evidence behind each decision in the order it became available. The next technician should be able to pick up the repair without having to reconstruct every thought that led to a decision.

Consider two repairs that start with an intermittent connection. In both cases the technician reseats the connector and repeats the same test twice.

| Case | First retest | Second retest | What the latest evidence tells us |
| --- | --- | --- | --- |
| A | Link restored | Link drops again | The fault recurred. |
| B | Link still drops | Link restored | The latest test passed. Long-term recovery is unknown. |

Both records contain a pass and a failure. Their order changes the next decision. A future input format should preserve test conditions, sequence and negation. A missing retest leaves the outcome unknown.

## Learn from verified outcomes

Keep three facts separate in each record.

1. What did the model suggest, given the information available at that point?
2. What did the technician actually do?
3. What did the next check and the eventual repair outcome establish?

An untried suggestion has an unknown outcome. A check can be useful even when it only rules out a possibility. A successful repair after several steps does not tell us which step was decisive.

The aim is for the team to set acceptance criteria and for the model to adjust its estimates from verified results as cases accumulate. For example, suppose a future model estimates a 90% chance of a first-attempt fix for 100 comparable jobs. If only 70 succeed on the first attempt, investigate whether the model is overconfident for that group.

Changing a [decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html) changes which suggestions the system presents. To assess [calibration](https://scikit-learn.org/stable/modules/calibration.html), compare the original estimates with observed outcomes. Evaluate proposed updates on later jobs, including familiar cases where an earlier model performed well. The demo's board replacement score is uncalibrated and measures a different event.

## Measure when technicians need an expert

The technician follows the model's suggestions through one or more checks and repair attempts. If the problem persists and the technician cannot resolve it, they ask an expert. Count that job once, even if it takes several consultations.

**The long-term goal is for fewer than 5% of repair jobs to need expert help.** Early on, every job might need it. Technicians can ask for help whenever they need it, regardless of the current rate.

Track repair success, repeat repairs, elapsed time, number of steps and missed or delayed referrals alongside the referral rate. Compare recent batches as well as cumulative results. A shift toward easier jobs can make the rate fall even when the model has learned nothing.

## When could the referral rate fall?

Consider $N$ jobs with a known outcome at the end of frontline work. In the simplified model, each job ends in either an independent repair or a referral. Let $H_N$ count jobs referred to an expert, $E_N$ be the cumulative referral rate and $S_N$ the independent repair rate.

$$
E_N = \frac{H_N}{N}, \qquad S_N = 1 - E_N.
$$

Record the outcome after referral separately. Track open jobs, cancellations and jobs awaiting parts separately. If a team can close an unresolved job without a referral, add a third outcome. The second equality then no longer holds in general.

### How often can the team reuse experience?

Define a repair situation by the observations and steps that allow a solution to be reused. Set the grouping rules before looking at referrals. Each job belongs to exactly one group.

| Symbol | Meaning |
| --- | --- |
| $B_N$ | Jobs that inherently require an expert under current tools, permissions and available information. All are referred. Identify these independently of what the model has learned so far. |
| $K_N$ | Number of distinct situations among the remaining jobs that the team could learn to handle. |
| $h_{j,N}$ | Number of referred jobs in learnable situation $j$ among the first $N$ jobs. |
| $\bar h_N$ | Mean of these counts across the $K_N$ situations, including those with no referrals. Set it to zero if $K_N=0$. |

Counting the two sources of referrals gives

$$
E_N = \frac{B_N + \sum_{j=1}^{K_N} h_{j,N}}{N}
    = \frac{B_N}{N} + \frac{K_N}{N}\bar h_N.
$$

Suppose $B_N/N \to b$. If the number of learnable situations grows more slowly than the number of jobs, so $K_N/N \to 0$, and $\bar h_N$ stays bounded, the second term tends to zero. More generally, it suffices that $K_N\bar h_N/N \to 0$. Under these assumptions,

$$
E_N \to b, \qquad S_N \to 1-b.
$$

The assumption about repeat referrals concerns how well a team learns. It places no limit on how many times a technician may ask for help.

If $b=0$, the independent repair rate approaches one. If $b<0.05$, the cumulative referral rate eventually falls below 5%. At $b=0.05$, the limit alone cannot establish that the rate stays strictly below the target. A higher limit warrants examining what additional information, tools or training could make more cases solvable locally.

For example, suppose the first ten jobs present ten distinct situations. Each requires expert help once. All later jobs repeat those situations and the team resolves them independently. The cumulative referral rate starts at 100%, reaches 10% after 100 jobs and 5% after 200. It first falls below 5% on job 201.

### What can we infer about prediction accuracy?

Choose one decision point before any expert involvement. For this calculation, use the same jobs for both rates. If a job skips that point, the model abstains or an assessment is missing, report those exclusions and recompute both rates on the eligible subset.

Let $A_N$ be the fraction of model suggestions judged acceptable at that point. More than one action may be acceptable. If the only label is what the technician did, report agreement with the recorded action instead.

Let $q_{a,N}$ and $q_{u,N}$ be the referral rates among jobs with acceptable and unacceptable suggestions, respectively. An empty group's contribution is zero. Splitting the jobs by that assessment gives

$$
E_N = A_N q_{a,N} + (1-A_N)q_{u,N}.
$$

A technician can correct a poor suggestion unaided. A sensible early step can still lead to a difficult repair. Consequently, $E_N$ can differ from $1-A_N$.

One sufficient condition links the two limits. Suppose there is a constant $c>0$ such that $q_{u,N} \ge c$ whenever the group with unacceptable suggestions is nonempty. Then

$$
0 \le 1-A_N \le \frac{E_N}{c}.
$$

If $E_N \to 0$ for the same sequence of eligible jobs, then $A_N \to 1$. The condition can fail as technicians get better at catching mistakes. Meeting the 5% target alone cannot establish convergence of action accuracy.

## What to check on the next repair

Record the point where the technician got stuck and what the expert contributed. When the same situation occurs again, check whether the technician can use that information to finish the repair independently. Track repeat referrals for familiar situations separately from referrals for new ones.
