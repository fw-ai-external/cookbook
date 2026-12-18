---------------------------- MODULE Rollout ----------------------------
EXTENDS Naturals, FiniteSets, Sequences

\* One group per optimizer step. A row holds a version reservation while
\* incomplete. Physical slots are released individually on draw completion.
CONSTANTS Rows, Copies, Slots, Ahead, Retries, Buffered
VARIABLES phase, live, attempts, submitted, ready, published

vars == <<phase, live, attempts, submitted, ready, published>>
Ids == 1..Rows
Waiting == {i \in Ids : phase[i] = "retry"}
Held == {i \in Ids : phase[i] \in {"running", "retry", "ready"}}
Active == Cardinality({pair \in Ids \X (1..Copies) : pair[2] <= live[pair[1]]})
Version == Len(published)

Init ==
    /\ phase = [i \in Ids |-> "new"]
    /\ live = [i \in Ids |-> 0]
    /\ attempts = live
    /\ submitted = live
    /\ ready = <<>>
    /\ published = <<>>

Start(i) ==
    /\ Active + Copies <= Slots
    /\ \/ i \in Waiting
       \/ /\ Waiting = {}
          /\ phase[i] = "new"
          /\ Cardinality(Held) < Ahead + 1
    /\ phase' = [phase EXCEPT ![i] = "running"]
    /\ live' = [live EXCEPT ![i] = Copies]
    /\ submitted' = [submitted EXCEPT ![i] = Version]
    /\ UNCHANGED <<ready, published, attempts>>

Retire(i) ==
    /\ phase[i] = "running"
    /\ live' = [live EXCEPT ![i] = @ - 1]
    /\ UNCHANGED <<submitted, published>>
    /\ IF live[i] > 1 THEN UNCHANGED <<phase, attempts, ready>>
       ELSE \/ /\ phase' = [phase EXCEPT ![i] = "ready"]
               /\ ready' = Append(ready, i)
               /\ UNCHANGED attempts
            \/ /\ UNCHANGED ready
               /\ IF attempts[i] < Retries
                  THEN /\ phase' = [phase EXCEPT ![i] = "retry"]
                       /\ attempts' = [attempts EXCEPT ![i] = @ + 1]
                  ELSE /\ phase' = [phase EXCEPT ![i] = "discarded"]
                       /\ UNCHANGED attempts

\* FIFO admits by completion order, regardless of age. Buffered selection
\* may choose any fresh group. Eviction is an explicit atomic model step.
Take(j) ==
    LET i == ready[j]
        fresh == Version <= submitted[i] + Ahead
    IN  /\ Buffered \/ j = 1
        /\ IF Buffered /\ ~fresh
           THEN /\ phase' = [phase EXCEPT ![i] = "discarded"]
                /\ UNCHANGED published
           ELSE /\ phase' = [phase EXCEPT ![i] = "published"]
                /\ published' = Append(published, i)
        /\ ready' = SubSeq(ready, 1, j-1) \o SubSeq(ready, j+1, Len(ready))
        /\ UNCHANGED <<live, attempts, submitted>>

Done == \A i \in Ids : phase[i] \in {"discarded", "published"}
Advance == (\E j \in 1..Len(ready) : Take(j)) \/ (\E i \in Ids : Start(i) \/ Retire(i))
Next == Advance \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Advance)
Capacity == Active <= Slots /\ Cardinality(Held) <= Ahead + 1
Once == Cardinality({i \in Ids : phase[i] = "published"}) = Version
Fresh == Buffered => \A j \in 1..Version : j - 1 <= submitted[published[j]] + Ahead
Terminates == <>Done
========================================================================
