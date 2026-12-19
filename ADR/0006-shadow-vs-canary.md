# ADR 0006: Shadow mirrors, canary splits traffic; never both

- Status: Accepted
- Scope: `kern/shadow.py`, `kern/canary.py`, serving routes

## Context

Two rollout modes exist because two different questions need answering. A
candidate might be *accurate but unproven* (how does it compare on real
traffic?) or *proven but risky* (what happens to users if it is wrong?). One
mechanism cannot answer both.

## Decision

- **Shadow**: the candidate receives a copy of production traffic; its
  predictions are recorded, never returned. It answers "how would the
  candidate have done?" with zero user risk.
- **Canary**: a fraction (`0 < fraction < 1`) of requests is *answered* by
  the candidate. It answers "what actually happens?" and is the only step
  where users can observe a difference.
- The two are mutually exclusive: attaching one detaches the other, both in
  the database and in this process's state. A version identical to production
  can neither shadow nor canary itself, and a schema mismatch is refused at
  attach time and cleared at startup.

## Consequences

- Rollouts have an escalation path: shadow → report → canary → report →
  promote, each step gated by evidence from the previous one.
- The mutual exclusion keeps attribution clean: paired samples in a shadow
  report are never contaminated by canary routing.
- Cost: two mechanisms to maintain, and a shadow that is silently inactive
  until enough paired outcomes arrive (`shadow_min_samples` guards the
  verdict).
