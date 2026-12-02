# Resident PPO completion forecasts

In the launch manifest, set `resident_scheduler.prediction_mode` to `task_progress`
to enable task-reported progress for the group's `benefit` policy. Omit the field
or set it to `profile` with all options below disabled to keep the original predictor with no progress reporting.
No per-task overrides are required.

At a resize boundary the deciding task is ready for its next generation phase.
For admitted peers the scheduler takes one snapshot of their latest phase reports
and uses it in both the baseline and every candidate. Running phases retain their
slots; a peer waiting to sync retains training slots but still needs generation
slots. For a running phase the predicted residual is the profiled duration minus
elapsed execution time, floored at zero. Waiting time is simulated, not subtracted.
Absent or mismatched reports fall back to the original phase start for that peer.

By default this is phase-level progress: a rollout can outlast its
profile. Future steps, hypothetical DP sizes, reconfiguration cost, SLO reference
times and safe resize boundaries are unchanged. In progress mode `shrink-admit`
audit records include `peer_progress` (phase, active flag, observed age in seconds).

## Independent experiment switches

Merge these fields into the existing `resident_scheduler` object in the launch manifest:

```json
{
	"prediction_mode": "task_progress",
	"tail_progress": true,
	"online_ewma": true,
	"ewma_alpha": 0.5,
	"overlap_resize": true
}
```

All three booleans default to `false`. For ablations, keep the same jobs, seed,
arrival schedule, hardware and `prediction_mode`; enable one boolean at a time.
The audit field `prediction_options` identifies runs with any experimental option.

* `tail_progress`: Enables phase reports even in `profile` mode. During rollout the
	replay buffer reports sampleable prompt groups versus the target; during the
	final actor update the leading FSDP rank reports completed mini-batches across
	epochs. Because rollout prompt groups decode in parallel, rollout stays on
	`max(0, duration - elapsed)` until `elapsed >= 0.8 * duration` or `done / total >= 0.75`,
	and only extrapolates from the work count once `done / total >= 0.75`. For
	serial training mini-batches or tail rollout counts, extrapolate the observed
	rate, reserving at least one average unit or the time since the last completion,
	whichever is longer. These units are not equal FLOPs. When no eligible count is
	available (including sync or late rollout with `< 75%` done), use the mean
	remaining time among the last 32 same-task, same-stage, same-DP durations that
	exceeded the elapsed time. With no such sample, use the nominal residual with a
	floor of 25% of the larger of elapsed and nominal time (at least 1 ms). This is
	an overrun heuristic, not a latency bound. Candidate and baseline share the
	`residual_seconds` estimate.
* `online_ewma`: At step boundaries, update the measured stage's duration as
	`alpha * observation + (1 - alpha) * previous`, initialized from the manifest.
	Samples cover active lease time, excluding queue waits. Histories are separate
	by task and DP (both DP sizes for sync). Unobserved sizes retain their profile;
	deadline and SLO criteria retain their original reference. `ewma_alpha` must
	be in `(0, 1]`. EWMA alone does not enable within-stage work counters.
* `overlap_resize`: Model the resizing task holding its previous training slots
	while waiting for both target leases. During reconfiguration admitted peers
	may advance on nonconflicting slots. New peers wait for the resize to finish.
	If an active rollout peer currently holds a target rollout slot, add a 25%
	tail-risk wait buffer (`0.25 * max(duration, elapsed)`) to avoid optimistically
	holding training slots while waiting on a long-tail generation; stale peer
	reports that conflict with held training slots are dropped individually instead
	of discarding all peer snapshots. This changes the simulation only, not real
	GPU ownership or safe boundaries.

Compare measured makespan, deadline/SLO violations and resize counts as well as
ETA error. A trace contains only the outcome of the selected allocation; use
paired runs to evaluate whether a different decision would actually save time.