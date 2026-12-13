# The bug that made my model beat Spark

*Speculative execution, a Bayesian hedging rule, and an honest benchmark against a two parameter heuristic.*

Every data platform team eventually has the same conversation. A heuristic has been running in production for years. It has two knobs, nobody remembers why the defaults are what they are, and it is obviously not optimal. Someone proposes replacing it with a model. This article is about one instance of that conversation, speculative execution in batch engines, and about how I found out that the model was not the improvement I thought it was.

## The problem

A batch stage is a set of tasks that must all finish before the next stage starts. Its duration is the duration of its slowest task. In a large cluster a few percent of task attempts land on a degraded node: a noisy neighbour, a disk that is about to fail, a throttled network link. Those attempts run three to twelve times slower than their peers, and they alone decide when the downstream DAG proceeds.

The standard defence is speculative execution. When a task looks slow, launch a copy on another node and keep whichever finishes first. Spark's version is typical: once 75% of the stage has finished, copy any task that has been running longer than 1.5 times the median runtime of the finished ones. It is blunt. It ignores partition sizes, so a large but healthy partition gets copied for no reason. It waits for three quarters of the stage before doing anything. It offers no way to say how much compute you are willing to spend for how much latency.

All three complaints suggest the same fix: model the runtime distribution and make the decision properly.

## The model

I modelled each attempt's log runtime as a mixture of two linear regressions on log input size. One component is a healthy attempt. The other is a slow attempt that shares the slope but has an offset and wider noise. It is fitted by EM on historical stages with no labels. On synthetic data it recovers the slope, the noise and a slowdown of about seven times with no trouble.

The useful part is what the model says about a task that is still running. If an attempt of a given size has survived t seconds, Bayes gives the posterior probability that it is a slow attempt, and the residual life is a mixture of truncated log normals. Launching a copy at time t means the task now finishes at t plus the minimum of the residual life and the copy's runtime plus a launch overhead. That gives a clean decision rule. Launch the copy if the expected time saved exceeds λ times the expected slot seconds the copy consumes. λ is the knob Spark never had: the price of compute in units of latency.

## The benchmark

I built a discrete time simulator of a 200 task stage, with copies drawn from pre generated runtimes, so every policy faces identical randomness and comparisons are paired. There are four scenarios: node stragglers only; heavily skewed partition sizes; hidden skew, where some tasks are intrinsically heavy in a way their size does not reveal; and a shift where the straggler rate triples after training. Every policy family is swept over its parameter and tuned on 60 stages under a compute budget, then reported on 150 separate stages with bootstrap intervals.

The first results were pleasing. At a 5% compute budget the model beat tuned Spark by 3.7% of makespan on node stragglers and by 3.7% under shift, with intervals that excluded zero. It lost slightly on skewed stages, which I put down to tuning.

## The trace

Before writing anything up, I added a demo that prints every copy the model launches along with its posterior, its estimated gain and its estimated cost. The first line read: gain 11.2 seconds, cost 34.8 seconds, λ 0.75. The threshold was 26.1. The rule had launched a copy that its own criterion rejected.

The cause was ordinary and instructive. I estimated both expectations by Monte Carlo with a few hundred fresh draws on every call. Early in a run the slow component has a posterior weight of about 5%, so the gain depends on a dozen samples, and its estimate varied by more than 15% between calls for the same task at the same time. The policy re-evaluates every running task every two seconds. A decision rule that is re-evaluated with fresh noise hundreds of times is a repeated noisy test. The maximum of many noisy estimates eventually crosses any threshold, and the policy launches copies its expected value does not justify.

The fix is to condition on the component of both the running attempt and the copy, integrate each of the four combinations on a fixed stratified grid, and weight by the exact posterior. The decision becomes a deterministic function of size and elapsed time. A test checks it against a 200,000 sample estimate.

Then I reran everything. The advantage on node stragglers dropped from 3.7% to 0.5%, with an interval straddling zero. On skewed stages the model now lost by 6.2%. Only the shift scenario kept a real win, 2.1%. The noisy rule had been launching 20% to 100% more copies than its threshold allowed. Those extra copies were blind insurance, and blind insurance was what the skewed stages rewarded.

## Why the heuristic is hard to beat

The more interesting lesson came from the two "obvious improvements".

The first is to normalize Spark's rule by partition size, so that a large but healthy partition is not copied. It is exactly the fix the first complaint suggests, and it removes many wasted copies. It also costs 7% to 10% of makespan on skewed stages. The second is the model with a per task objective, which minimizes each task's own expected completion time. It makes the same mistake for the same reason and loses 4% to 9%.

Both are right about each individual task and wrong about the stage. The stage waits for its largest partitions. A few percent of those are on slow nodes, and you cannot tell which until they have run for most of their expected time. Spark's indiscriminate early copies of everything still running after 75% are, in effect, cheap insurance on the critical path. What looks like waste at the level of a task is hedging at the level of the stage. A rule that optimizes the wrong objective very precisely is worse than a crude rule that optimizes the right one by accident.

Changing the model's objective to the stage makespan (counting only time saved beyond the projected finish of the other tasks) recovers most of the gap, but not all of it. The decision is still myopic, copy now or never, one task at a time. On the largest partitions the early posterior is still close to the prior, and any price of compute low enough to insure them also accepts too many cheap copies elsewhere.

## What I would tell a platform team

Turn speculation on. In the straggler scenario it cuts makespan by about 69% and reduces total slot seconds, because killing a ten times straggler frees more capacity than the copy uses. Tune the multiplier rather than the gating. Do not normalize the rule by partition size, however wasteful its copies of large partitions look.

A learned runtime model is worth its operational cost where straggler behaviour drifts, which is where it measurably wins here, and where you need an explicit, defensible exchange rate between compute and latency. Do not expect it to beat a tuned heuristic on a stable cluster.

And trace your decision rules before you trust your benchmark. The model's best result in this project was produced by a bug, and it would have shipped as a finding if I had not printed the numbers behind a single decision.

The code, the simulator, the tests and every number in this article are in the repository: https://github.com/julianodutraa/straggler-hedge
