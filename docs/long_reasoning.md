# Long reasoning on small models

Small models (Qwen3-0.6B and 1.7B here) write long replies fluently, but
they go wrong long before they stop. This page covers what `ChatSession`
offers against that and what a live canary measured.

## What the session offers

- **Presence penalty** (`SamplingParams.presencePenalty`): subtracted from
  the logit of every token the reply has already sampled, which makes a
  loop less likely to start. Qwen suggests up to 1.5 for its quantized
  models.
- **Thinking budget** (`ChatSession.thinkingBudget`,
  `LocalModel.chat(thinkingBudget:)`): with `enableThinking`, reasoning
  that reaches the budget gets `thinkingCutoff` fed as if generated, and
  the model answers from there (`ChatTurn.thinkingCut`).
- **Loop detection** (`RepetitionGuard`): a reply that ends in the same
  block of tokens repeated closes its reasoning like the budget does, or
  ends, outside the reasoning (`ChatTurn.stoppedOnRepetition`).
- **Line checks** (`send(checkLine:, lineRetries:)`): each line is
  checked when it ends, the last one too when the reply ends without a
  newline, and a stop that `onText` asks for on the token ending a line
  comes after that line's check. A rejected line is rewound and sampled
  again,
  hotter than `sampling`, up to `lineRetries` times; then the reply ends at
  the last line that passed (`ChatTurn.stoppedOnCheck`). Rewinding is a
  step on Qwen3 and a line's worth of tokens on LFM3, from the checkpoint
  at the previous line.
- **Restarts** (`send(restarts:)`): a reply whose line fails on every
  retry starts over from the prompt with a fresh seed, up to `restarts`
  times (`ChatTurn.restarts`, `ChatTurn.discardedTokens`). A session
  seeded `s + 104729 * k` samples as restart k of one seeded `s`.
- **Inserted text** (`send(insert:)`): after each generated token a tool
  may write the next part of the reply, for example the result of a sum
  the model has just written out. The model continues from it
  (`ChatTurn.insertedTokens`). `Calculator.complete` is such a tool: when
  a line ends in an arithmetic expression and `=`, it writes the result.

## The canary

`tool/reasoning_canary.dart` gives the model a running sum: add N
two-digit numbers one at a time, one line per step, `i: previous + number
= total`. Every line can be graded as it streams in, and each mistake is
one of:

| Kind | The line |
|---|---|
| `format` | is not `i: a + b = c` |
| `step` | has the wrong step number |
| `operand` | adds a number other than the step's |
| `carry` | does not start from the line before's total |
| `arithmetic` | adds wrong |

The canary reports how many steps were right before the first mistake.
Options: `--indexed=on` labels each number with its step (`31) 71`),
`--verify=on` rejects wrong lines through `checkLine`, and
`--calculator=on` writes each sum through `insert`, from the model's own
two numbers, so the model still has to count, find and carry. With
`--verify=on`, `--restarts=N` starts a round over from the prompt when a
line fails on every retry, and `--segment=N` works a round in fresh
sessions of N steps each ([Segments](#segments)).

```bash
dart run tool/reasoning_canary.dart <bundle> --context=8160 \
  --steps=25,50,100,200 --rounds=24 --indexed=on --calculator=on \
  --out=build/canary/run.jsonl
```

## Results

Qwen3 Q8 on an Apple silicon Mac (Metal), context 8,160, temperature 0.7,
top-k 20, top-p 0.8, seeds 1 to 6, six rounds a length. Each cell is the
median count of steps right before the first mistake, with the rounds
fully right in parentheses. Plain runs also had 300-step rounds,
whose first mistakes are counted in the last column. A 200-step answer is about 4,000 tokens.

| Model and conditions | N=25 | N=50 | N=100 | N=200 | First mistakes |
|---|---|---|---|---|---|
| 0.6B | 25 (4/6) | 29 (1/6) | 10 (0/6) | 5 (0/6) | operand 4, arithmetic 11, carry 3 |
| 0.6B, indexed | 25 (5/6) | 50 (4/6) | 66 (2/6) | 50 (0/6) | arithmetic 12, carry 1 |
| 0.6B, indexed, verified | 25 (5/6) | 50 (4/6) | 67 (2/6) | 67 (0/6) | arithmetic 2 |
| 0.6B, indexed, calculator | 25 (6/6) | 50 (6/6) | 100 (5/6) | 199 (3/6) | operand 2, carry 1, step 1 |
| 1.7B | 25 (4/6) | 36.5 (2/6) | 39.5 (1/6) | 39 (0/6) | operand 11, arithmetic 10, format 2 |
| 1.7B, indexed | 25 (4/6) | 41 (3/6) | 44 (1/6) | 61.5 (0/6) | arithmetic 16 |
| 1.7B, indexed, verified | 25 (5/6) | 50 (5/6) | 44 (1/6) | 70.5 (0/6) | arithmetic (rejected 5 times) |
| 1.7B, indexed, calculator | 25 (6/6) | 50 (6/6) | 100 (6/6) | 200 (6/6) | none |

What the runs show:

- **Plain, both models lose their place.** 0.6B also often quits early,
  writing a tenth of a long list. The bigger model holds about twice as
  long, but its first mistakes are still half finding the wrong number.
- **Numbering the inputs removes those.** With each number labeled, no
  round of either size added the wrong number first. What is left is
  adding wrong, and then 0.6B and 1.7B are about the same.
- **Checking and resampling fixes only slips.** A wrong line the model is
  unsure of comes back right on a hotter retry, for about 1.1 times the
  tokens. A wrong sum it is sure of comes back wrong on every retry, so
  verified rounds stop there.
- **A calculator removes the rest.** With the sums written for it, 1.7B
  got every round right up to 200 steps, and 0.6B 21 of 24, its last
  mistakes again finding or carrying a number. The calculator writes
  about 30% of the reply's tokens.

In short: make each step depend only on what is in front of the model,
check its lines to catch slips, and give a tool what the model gets
confidently wrong. A bigger model alone moved none of these limits much.

### Longer sums

With the GPU attention no longer capped at 8,160 positions, the best
setup above ran 500 and 1,000 steps: indexed, calculator, seeds 1 to 12
at 500 and 1 to 4 at 1,000, in a 24,576-token context (32,768 at 1,000).

| Model and conditions | Steps | Rounds right | Median steps right | Seconds a round |
|---|---|---|---|---|
| 1.7B | 500 | 4/12 | 264 | 229 |
| 1.7B, verified, 4 restarts | 500 | 5/12 | 400.5 | 358 |
| 1.7B | 1,000 | 0/4 | 156.5 | 688 |
| 1.7B, verified, 4 restarts | 1,000 | 0/4 | 156.5 | 399 |
| 0.6B, verified, 4 restarts | 25 to 200 | 24/24 | | |
| 0.6B, verified, 4 restarts | 500 | 4/12 | 233 | 303 |

- **Past 200 steps the first mistakes are walls.** All of 1.7B's are
  `operand`, and 7 of 8 at 500 steps add the number of the next label: a
  line `145: …` adds the number after `146)`. 0.6B skips a label instead,
  `200:` after `198:` in three rounds. A wall comes back on every retry,
  the same line token for token, and every restart reaches it: of the
  eight 1.7B rounds, verifying got past only two first mistakes, at
  steps 75 and 80, and one of those rounds then stopped at step 184.
- **The walls come from the length of the prompt, not the numbers.** A
  seed's first numbers are the same at every length. Seeds 2 to 4 were
  right at 500 steps (seed 3 once verified) but met walls at steps 128
  to 217 at 1,000, and seeds 5 and 6 met theirs at steps 145 and 169 of
  a 500-step prompt, though every 200-step round of the table above was
  right. The longer the list, the less surely the model finds a label
  in it.

### Segments

`--segment=N` works a round in fresh sessions of N steps each. Each is
asked for its own steps only, from the total the reply reached before it
(`RunningSumTask.segmentPrompt`), so one number is carried between them
and the model still finds, counts and carries every step. With 200 steps
a segment, a 12,288-token context and otherwise as above:

| Model and conditions | Steps | Rounds right | Whole prompt | Seconds a round |
|---|---|---|---|---|
| 1.7B | 1,000 | 2/4 | 0/4 | 372 |
| 1.7B, verified, 4 restarts | 500 | 9/12 | 5/12 | 179 |
| 1.7B, verified, 4 restarts | 1,000 | 3/4 | 0/4 | 395 |
| 1.7B, verified, 4 restarts | 2,000 | 1/2 | does not fit 32,768 | 575 |
| 0.6B, verified, 4 restarts | 500 | 10/12 | 4/12 | 105 |
| 0.6B, verified, 4 restarts | 1,000 | 2/4 | | 219 |

- **Segments take the length walls away.** Seeds 2 to 4 at 1,000 steps
  and seeds 5, 6 and 10 at 500 were all right, and so were 0.6B's
  rounds that skipped 199. 1.7B's seed 2 got all 2,000 steps right:
  about 44,900 tokens in 818 seconds, with two restarts.
- **Some walls stay inside a segment**, the same on every try. 1.7B's
  seed 1 adds the wrong number at step 695 at 1,000 and 2,000 steps,
  verified or not, seed 8 at 384, and seed 9 at 113, in the first
  segment. 0.6B's are at 266, 491, 499 and 571.
- **A segment's end is a new place to slip.** One segment that should
  have ended at line 800 closed at 799 with `This is the final output as
  requested.`, and 1.7B's seed 11 writes a wrong label or a closing line
  for line 500 on every restart.
- **Segments are faster.** Attending over at most about 6,200 positions
  instead of up to 30,500, 1.7B wrote about 55 tokens a second instead of
  31, and a 1,000-step round took 372 seconds on average instead of
  688.

The canary stops a segment on the newline of its last line, and before
`ChatSession` checked a line ahead of such a stop, that line went
unchecked: the first segmented runs passed a repeated `499:`.

Shorter segments trade one kind of mistake for the other. Rounds right,
all verified with 4 restarts:

| Model | Steps a segment | 500 steps | 1,000 steps |
|---|---|---|---|
| 1.7B | 200 | 9/12 | 3/4 |
| 1.7B | 100 | 11/12 | 0/4 |
| 1.7B | 50 | | 3/4 |
| 0.6B | 200 | 10/12 | 2/4 |
| 0.6B | 100 | 11/12 | 2/4 |
| 0.6B | 50 | | 4/4 |

- **The walls inside a segment go too.** With the same numbers in
  segments of 100, 1.7B gets past steps 113, 384 and 695. 0.6B still
  stops at 491 and meets a new wall at 695. In segments of 50 neither
  model met one. So these walls also come from how much the prompt
  holds, not from the numbers alone.
- **There are more ends to slip on.** Every round 1.7B lost in segments
  of 100 or 50 stopped on the last line of a segment (500, 700, 800 or
  900), on every retry and restart.

So the limit at these lengths is how much one context holds, not how
long the model reasons. A task cut into pieces small enough to be
reliable, with a little state carried between them, runs as far as
there is time. How small is for each model to say, and four rounds of
1,000 steps say it only roughly: 0.6B did best at 50 steps, while 1.7B
did no better at 50 than at 200.

## Word problems

A running sum says where each calculation goes. A word problem does not:
the model has to turn sentences into the right calculations first.
`tool/word_problem_canary.dart` follows a stock of goods through N
changes (receives, sells, buys boxes of, ships out crates of, doubles or
triples, splits among branches and keeps one share), asks for the final
count on an `Answer:` line, and grades the answer and every `expression =
result` the reply writes. A wrong answer is counted as `arithmetic` when
any calculation was wrong, `setup` when all were right, and `noAnswer`
when no number came out. `--example=on` (the default) adds a worked
example problem to the prompt, `--calculator=on` writes results through
`Calculator.complete`, `--thinking=on --budget=… --guard=on` lets
the model reason first, and `--votes=N` solves each problem N times and
grades the commonest answer too. `--numbered=on` and `--shares=off` are
described under long problems below.

```bash
dart run tool/word_problem_canary.dart <bundle> --context=8160 \
  --steps=2,4,6,8 --problems=15 --thinking=on --budget=4096 --guard=on \
  --calculator=on --example=off --temperature=0.6 --top-p=0.95 \
  --out=build/words/run.jsonl
```

Same models and machine, 15 problems a length (60 a row). Thinking off
ran at temperature 0.7, top-p 0.8, with the example; thinking on at
temperature 0.6, top-p 0.95, top-k 20, as Qwen recommends. Cells are
problems answered right; the last column counts calculations written
wrong.

| Model and conditions | N=2 | N=4 | N=6 | N=8 | Right | Wrong calculations |
|---|---|---|---|---|---|---|
| 0.6B | 4 | 0 | 0 | 0 | 4 | 45/347 |
| 0.6B, calculator | 3 | 1 | 1 | 0 | 5 | 1/324 |
| 0.6B, thinking 2,048, example | 8 | 5 | 4 | 2 | 19 | 47/415 |
| 0.6B, thinking 2,048, example, calculator | 8 | 6 | 4 | 3 | 21 | 2/392 |
| 0.6B, thinking 4,096 | 9 | 7 | 4 | 9 | 29 | 6/285 |
| 0.6B, thinking 4,096, calculator | 10 | 6 | 3 | 12 | 31 | 0/271 |
| 1.7B | 9 | 6 | 5 | 4 | 24 | 62/445 |
| 1.7B, calculator | 9 | 8 | 5 | 6 | 28 | 0/388 |
| 1.7B, thinking 2,048, example | 15 | 13 | 13 | 12 | 53 | 6/482 |
| 1.7B, thinking 2,048, example, calculator | 14 | 13 | 9 | 13 | 49 | 0/519 |
| 1.7B, thinking 4,096 | 14 | 12 | 12 | 14 | 52 | 24/243 |
| 1.7B, thinking 4,096, calculator | 14 | 14 | 14 | 13 | 55 | 0/221 |

With thinking on, what mattered most was whether the model closed its
reasoning itself or the budget closed it:

| Model and conditions | Closed itself | Cut at the budget |
|---|---|---|
| 0.6B, thinking 2,048, example | 16/28 | 3/32 |
| 0.6B, thinking 2,048, example, calculator | 16/30 | 5/30 |
| 0.6B, thinking 4,096 | 26/44 | 3/16 |
| 0.6B, thinking 4,096, calculator | 28/47 | 3/13 |
| 1.7B, thinking 2,048, example | 30/31 | 23/29 |
| 1.7B, thinking 2,048, example, calculator | 34/35 | 15/25 |
| 1.7B, thinking 4,096 | 49/50 | 3/10 |
| 1.7B, thinking 4,096, calculator | 50/53 | 5/7 |

What the runs show:

- **Here the order reverses: thinking first.** Without it, 0.6B gets
  almost nothing past two steps, and the calculator cannot help a model
  that sets the problem up wrong. Thinking about doubles 1.7B's right
  answers and takes 0.6B's from 4 to about 30.
- **Give the thinking room.** Reasoning cut at the budget is mostly
  wrong, and cut replies often wrote the example's answer before the real
  one. At 4,096 tokens without the example, 0.6B closed its reasoning
  itself in three quarters of the problems and answered about half right.
  The budget and the example changed together, so the runs do not say
  which mattered; the cuts falling by half points to the budget.
- **The calculator removes wrong calculations, not wrong answers.** Every
  run with it wrote at most two wrong results, but it gained only a few
  answers: what is left is misreading the problem (`setup`) and reasoning
  that never finished.
- With 15 problems a length, a difference of two or so in a cell is
  noise.

On word problems, a calculator helps only once the model reliably knows
what to calculate; until then, reasoning time is worth more than
arithmetic.

### One sentence decides most misreadings

At 4,096 tokens with the calculator, 1.7B answered every one of the 31
problems without a sharing step right. All its wrong answers came from
"splits the … equally among k branches and keeps one share": it kept
the whole stock, or took one share away from it. Rewording the step as
"divides the … into k equal shares, keeps one share and gives the other
k − 1 away" made it worse, 15 of 29 problems with such a step right
against 24: told where the other shares go, the model more often kept
counting them ("the total remains the same"). The canary keeps the first
wording. On these problems, then, `setup` errors measure how a sentence
reads to the model as much as how well it reasons, and one wording moves
nine answers in sixty.

### Voting

Self-consistency samples several replies and keeps the commonest answer.
0.6B solved each problem five times (thinking 4,096, calculator, no
example); its first replies reproduced the single run above exactly.

| Answers kept | N=2 | N=4 | N=6 | N=8 | Right | Time |
|---|---|---|---|---|---|---|
| 0.6B, first reply | 10 | 6 | 3 | 12 | 31 | 15 min |
| 0.6B, majority of 3 | 11 | 8 | 5 | 11 | 35 | about 58 min |
| 0.6B, majority of 5 | 11 | 9 | 6 | 11 | 37 | 97 min |
| 0.6B, any of 5 right | 13 | 13 | 9 | 13 | 48 | |
| 1.7B, one reply | 14 | 14 | 14 | 13 | 55 | 31 min |

- **Voting helps a little.** Five votes gained 6 answers, mostly on
  problems with a sharing step (7 to 11 of 29); keeping only replies
  that closed their reasoning themselves changed nothing.
- **The bigger model is the better buy.** One 1.7B reply took a third of
  the time of five 0.6B replies and got 18 more answers right. A
  misreading 0.6B is sure of wins the vote as a confident sum does a
  retry.
- **The right answer is often there.** In 48 problems at least one of
  the five replies was right, so a check that could tell a right reply
  from a wrong one would be worth far more than counting votes.

### Long problems and numbered sentences

At 12 to 32 steps, 1.7B (thinking 4,096, calculator, no example) fell
to 25 of 60, and most replies ran into the budget. Two kinds of error
joined the misread sharing step: sentences skipped, and replies that
gave an answer without writing any work. Leaving the sharing step out
(`--shares=off`) separates length from that sentence; `--numbered=on`
shows the problem one numbered sentence a line (`Start:`, `1:`, `2:`,
…, `Question:`) and asks for one line a sentence that starts with its
number, such as `3: 1186 - 6 * 30 = 1006`. The calculator reads the
expression after the colon. Same problems in every row:

| 1.7B, thinking 4,096, calculator | N=12 | N=16 | N=24 | N=32 | Right | Cut | Mean tokens |
|---|---|---|---|---|---|---|---|
| Sharing steps | 9 | 8 | 2 | 6 | 25 | 35 | 4,473 |
| Sharing steps, numbered | 11 | 10 | 10 | 7 | 38 | 9 | 3,060 |
| No sharing steps | 13 | 10 | 5 | 6 | 34 | 18 | 3,420 |
| No sharing steps, numbered | 15 | 14 | 11 | 15 | 55 | 0 | 2,033 |

- **Length alone breaks the model.** Without the sharing step, 1.7B
  still got only 11 of 30 at 24 and 32 steps; half of those replies were
  cut at the budget, and seven gave no work at all.
- **Numbering fixes it.** One short line a sentence keeps the model on
  its place and keeps the reasoning short: no reply was cut, tokens and
  time fell by about 40 percent, and 55 to 57 of 60 came out right
  across three runs. The few left were a line number off by one or two,
  which made the model drop or skip a sentence.
- **The sharing step is what is left.** With it, numbering gained 13
  answers, but 19 of the 22 still wrong went wrong first at a sharing
  step: the stock kept (`922 = 922`), one share given away
  (`597 - 597 / 3`), or one taken off (`2022 - 1`). Numbering stops a
  model losing its place, not misreading a sentence.

How the sample line is shown matters. With the bare sample
`"3: 1186 - 6 * 30 = 1006"`, five replies with sharing steps copied it
into their own third line, and all five were wrong; the sample with
numbers fixes the form, and the model took it for part of the problem.
Describing the line in words instead left the copies out but broke the
form: 34 to 45 of 60 replies wrote lists such as `1: 849, 849, 849 +
150`, which the calculator cannot complete, and the right answers did not
move (32 and 56). Tying the sample to a sentence of another problem
("if sentence 3 of another problem said … that line would be …") kept
both the form and the problem apart, and is what the table shows.

### Checking lines, then starting over

Numbered sentences make each line of the answer checkable from the
problem alone, without knowing its answer.
`WordProblem.checkNumberedLine` passes a line `k: …` when k follows the
line before, the calculation starts from that line's count (the starting
stock for 1), every other number comes from sentence k (2 for doubles, 3
for triples, or a product of two of its numbers, such as 504 for 9 boxes
of 56), and an `=` gives the new count. An `Answer:` passes after the
last sentence's line, with its count. Run over the replies recorded
above, it flagged 21 of 22 wrong answers with sharing steps and all 5
without, and no right reply except three that had a wrong line and
recovered from it.

`--check=on` uses it as `checkLine`: a rejected line is sampled again,
hotter, up to `--retries` times, and the reply then stops.
`--attempts=N` solves a stopped problem again from the start with the
seed the next vote would have, up to N replies (`send(restarts:)`). Same problems and first
replies as the numbered runs above:

| 1.7B, numbered | N=12 | N=16 | N=24 | N=32 | Right | Mean tokens | Time for 60 |
|---|---|---|---|---|---|---|---|
| Sharing steps | 11 | 10 | 10 | 7 | 38 | 3,060 | 37 min |
| Sharing steps, check | 11 | 9 | 9 | 8 | 37 | 2,951 | 44 min |
| Sharing steps, check, 5 attempts | 15 | 15 | 14 | 13 | 57 | 4,744 | 59 min |
| No sharing steps | 15 | 14 | 11 | 15 | 55 | 2,033 | 24 min |
| No sharing steps, check, 5 attempts | 15 | 14 | 15 | 15 | 59 | 2,170 | 26 min |

The check run shared the GPU with another job part of the time, so its
time is high.

- **Resampling a line does not fix a misreading.** With the check
  alone, 21 replies with sharing steps stopped after five rejections of
  the same line, and the answers did not move: a hotter retry of a
  sentence the model reads wrong reads it wrong again.
- **Starting over does.** A new reply takes a different path through
  the problem. All 20 replies that passed on a later attempt were right;
  39 problems passed on the first reply, 13 on the second, 7
  later, and one never did. Of the 59 problems answered, 57 were right.
- **The check is what makes extra replies pay.** Voting five 0.6B
  replies gained 6 answers; spending the extra replies only where the
  check stopped one, and keeping the first that passes, gained 19 at
  about 1.5 times the tokens.

On long word problems, then: number the sentences so the model keeps its
place, check each line against its sentence, and start a stopped reply
over instead of retrying its line. Each step removes a kind of error the
step before could only expose.

### The last line, and 0.6B

The runs above checked a line only when a newline ended it. A reply
ends without one, so its last line, usually `Answer: …`, went
unchecked, and a reply that answered after too few lines passed. The
session now checks the last line too, as if it ended with a newline, and
rewinds it when rejected. Same problems as above, with 0.6B too:

| 1.7B and 0.6B | N=12 | N=16 | N=24 | N=32 | Right | Answered right | Mean tokens |
|---|---|---|---|---|---|---|---|
| 1.7B, sharing steps, check, 5 attempts | 15 | 15 | 14 | 14 | 58 | 58/59 | 4,870 |
| 0.6B, sharing steps, plain | 2 | 0 | 0 | 0 | 2 | | 3,976 |
| 0.6B, sharing steps, numbered | 1 | 0 | 4 | 1 | 6 | | 3,759 |
| 0.6B, sharing steps, check, 5 attempts | 5 | 2 | 4 | 1 | 12 | 12/53 | 8,326 |
| 0.6B, no sharing steps, check, 5 attempts | 7 | 8 | 4 | 2 | 21 | 21/55 | 6,852 |

The rows with a check ran after the fix; before it,
1.7B had 57 and 0.6B 10 and 21.

- **For 1.7B a passing reply is now almost always right**: 58 of the 59
  problems it answered.
- **0.6B misreads the ordinary sentences too.** It subtracts what the
  stock receives or buys (`668 - 9 * 56` for 9 boxes of 56 bought) and
  adds what it ships out. Those lines use the sentence's numbers, so they
  pass: of the problems 0.6B answered, a fifth to two fifths were
  right, and 31 and 19 of its last replies were cut at the budget. Checking the direction of each change too would pass the
  reading of every sentence from the model to the check.

Nor is it short of time. With a 16,384-token context and a 12,288-token
budget, no 0.6B reply was cut, and it answered 10 of 60 with sharing
steps and 22 without (12 and 21 at 4,096), at about 11,200 and 8,100
tokens a problem.

The pipeline, then, rescues a model that reads each sentence right in
some of its replies, by finding those replies. 1.7B is such a model on
these problems; 0.6B is not, and no amount of resampling or checking its
numbers changes that.

