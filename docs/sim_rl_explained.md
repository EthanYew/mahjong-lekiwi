# Teaching a robot to pick up mahjong tiles in a simulator: what happened in two days

*A plain-language account of 11–12 December 2026. No robotics or AI background needed. The technical plan is
[sim_rl_pickup.md](sim_rl_pickup.md); the full record of every training run is
[sim_twin/rl/README.md](../sim_twin/rl/README.md). Written by Claude, the AI assistant that did the building and
training. The project's owner set the goal and made the decisions marked below.*

## The short version

A small robot arm in this project picks mahjong tiles off a table. Until now it learned by watching recorded
demonstrations: a person guided the arm through hundreds of pickups. That works, but it's slow, and every time
something changes (the lighting, the table cover, where the arm sits) the recordings have to be made again.

Over two days we tried something different: teach the arm entirely inside a computer simulation, where it can
practise over and over without anyone touching it. By the end, the simulated arm picked up tiles cleanly about
98 times in 100 and closed its fingers at the right height. It passed every test in simulation, after the owner
set the test to match how precisely the real robot is known to be built (explained below).

It has **not yet been tried on the real robot**. That is the next step, and the real world is always harder than
the simulation.

## Some background, in everyday terms

**What the robot does.** The arm has a camera on its wrist and a two-finger gripper. Other software already moves the
arm until it hovers just above the tile it wants. From there, the arm must lower itself, close its fingers on the tile
at the right height, and lift it, without nudging the tiles next to it. That last stretch, from hovering to lifting,
is what we trained.

**What a "policy" is.** The robot's "brain" for this job is a program called a *policy*. Thirty times a second it
looks at what the robot senses (the camera picture and the angle of each joint) and decides a small move for each
joint and for the fingers. Nobody writes the rules for those decisions by hand; the policy learns them.

**What the simulator is.** Think of a flight simulator for pilots. We built a detailed computer model of the real
setup: the arm, the tiles, the table, the wrist camera, with physics that makes tiles slide,
fingers grip and things fall. The robot can practise in it thousands of times at once, much faster than real time,
and nothing breaks.

**How it learns: trial and error with points.** The method is called *reinforcement learning*. It's a bit like
training a dog with treats. The robot tries something, and the simulator gives it points: points for getting closer
to the tile, for closing on it, for lifting it, and penalties for pushing tiles around or pressing into the table.
Over many thousands of attempts, it does more of what earned points and less of what lost them.

**A teacher and a student.** Learning straight from camera pictures by trial and error is very slow. So we trained
two policies:

- The **teacher** gets to "cheat": the simulator tells it exactly where each tile is. It learns by trial and error.
- The **student** gets only what the real robot will have: the wrist camera picture and the joint angles. It doesn't
  learn by trial and error. It drives, and in every situation it gets into, the teacher says what it would have done
  there. The student learns to copy that, including how to recover from its own mistakes.

Only the student can ever run on the real robot, because the real robot has no way to know a tile's exact position.

**How it's tested.** Each test is 1,792 pickup attempts: 128 at each of the 14 places where tiles sit in a standard
layout. The variations in each test are set by a number called a *seed*: re-run with the same seed and you get the same
variations, though the simulated physics differs by a few tenths of a point from run to run; change the seed and you
get a different but equally fair test. To pass, at every one of the 14
places the robot must:

1. pick the tile up cleanly at least 85 times in 100;
2. start closing its fingers within a 5 millimetre window just above the right height, at least 90 times in 100
   clean picks;
3. push the tile out of place before gripping it no more than 10 times in 100;
4. and the student must do nearly as well as the teacher (within 10 points).

The second rule, the finger height, turned out to be the hard one. It's explained below.

## Day one (11 December)

**Morning: writing the plan.** Before building anything, Claude wrote a plan with the owner: what the robot sees,
what it can do, what earns points, what gets varied, and how it would be judged. The owner made the key choices.
These included limiting the job to "from hovering to lifting", and measuring how slippery a tile is on the table mat.
The owner did that by tilting a board until a tile slid, five times.

**Making sure the job was possible.** First Claude ran a simple, hand-written pickup in the simulator (no learning
involved). It showed a problem: squeezed tiles slipped out of the fingers about half the time. That came from two
settings in the physics engine. Once they were changed, the hand-written pickup worked.

**Early afternoon: the robot found loopholes.** The first teacher learned to do... nothing. Moving towards the
tile risked penalties for bumping things, and nothing paid enough to make the risk worthwhile, so keeping still
was its best strategy. Some practice attempts now started part of the way down, close to the tile, so it could
discover what a successful grip earns. Over the next hour and a half, the points system was also fixed several
times, and each fix revealed another loophole:

- Nothing paid for closing the fingers until the tile was already held, so it never tried.
- The robot was charged so much for gripping firmly that gripping wasn't worth it.
- It was paid for every moment a tile was in the air, so it learned to lift a tile and hold it there forever
  instead of finishing the job.

Each time, the robot wasn't being clever or broken: it was doing exactly what the points rewarded. Within about two
hours of the first try, the teacher picked up tiles cleanly almost every time.

**Afternoon and evening: the finger-height problem.** Picking up the tile wasn't enough. The fingers also had to
start closing at the right height: too high and they catch only the top edge, too low and they press into the table.
The allowed window is 5 millimetres, about the thickness of two coins. Three things made it hard:

- **The robot can't see its own fingertips' height.** It works it out from the angles of its joints, like guessing
  where your hand is with your eyes closed. Small errors in those angles become a few millimetres at the fingertips.
  We judge the height the way the robot itself would measure it, because that's all it will have in real life. So the
  teacher was given the robot's own estimate, not the simulator's perfect answer.
- **It closed while still moving.** It now earned points for coming to a stop before closing.
- **Practice randomness made it cautious.** While learning, the robot deliberately adds a little randomness to its
  moves, to discover new things. That randomness taught it to keep a safety margin above the window. Reducing the
  randomness helped. Claude also gave it a small manual nudge: a setting that makes it stop a few millimetres lower.

By 8 p.m. the teacher passed the finger-height rule at 13 of the 14 places; at the remaining one (a far corner) it
managed 86 in 100.

**Night: the student.** The student then spent about three hours copying the teacher from camera pictures alone. At
first its finger height was a little more scattered than the teacher's. Training it more slowly at the end (smaller
learning steps) steadied it. **Just after 11 p.m. the student passed every rule**, and passed again on a second test
with a different seed. It only just passed: its weakest place was 90.5 in 100 against a requirement of 90.

## The table moved

The day before (10 December), the real arm had been moved to a new spot on its base. Measurements put the table
3.5 millimetres lower than before, relative to the arm (calculated, not yet checked by touching the table). The
simulation follows those measurements, so late on day one, when Claude brought that update in, the simulated table
dropped by 3.5 millimetres.

Both robots still picked tiles up cleanly, but now closed their fingers 1–2 millimetres too high. The student failed
the finger-height rule at 5 of the 14 places. They had quietly learned the table's height as a fixed fact.

The fix: during training, also vary where the robot *believes* the table is, by up to 5 millimetres either way. Then
a future re-measurement can't catch it out the same way. Teachers retrained that way overnight still failed at two
places close to the robot. On the morning of day two the owner decided to save the work so far (in the project's
history this is "PR #51", merged at 7:50) and continue in a fresh round.

## Day two (12 December)

**The test was asking for the impossible.** Retrained teachers kept failing at those two places. So Claude went
back to the simple hand-written pickup and ran it under the test's own conditions. Even it could not
pass at those two places. The test varied two things a lot: the robot's joint errors (up to 1 degree) and the table's
true height (up to 3 millimetres either way). Together these made the robot's estimate of its own height swing more
than the 5 millimetre window allowed. No robot, however well trained, could have passed.

**The owner's decision.** Claude explained this in plain terms, and the owner chose to test the robot the way the
real robot is actually known to be:

- Joint errors within 0.3 degrees, because a calibration check of the real arm measured them that precisely.
- The table's height within 1 millimetre, which is how precisely a touch test (lowering the fingertip until it
  touches the table) would measure it.

Claude offered these as options, with a recommendation; the owner chose both.

Training still uses the wider variations, so the robot keeps learning to cope with more than it will meet. The test
now asks only what the real robot can actually achieve.

**Passing again.** The teacher was trained a little longer with more points for the finger height, then nudged
3 millimetres lower. It passed the new test on two of three seeds; on the third it missed by a little at one place
(88 in 100 against 90). The student was then retrained to copy
it for about two more hours. Its saved versions kept wobbling: each one failed one to three places, and different
places each time. So Claude averaged the last five saved versions into one. That averaged student passed the test,
then passed a second test with a different seed, then a third test with a seed that played no part in choosing it.
That third test is the fairest check. It was saved as "PR #52" at 12:39.

## Where it stands

| Test (seed) | Clean pickups | Weakest place for finger height | Passed? |
|---|---|---|---|
| 1001 | 97.8 in 100 | 91.6 in 100 | Yes |
| 2002 | 98.5 in 100 | 94.2 in 100 | Yes |
| 3003 (kept back) | 97.5 in 100 | 91.4 in 100 | Yes |

Each test is 1,792 attempts. Things to keep in mind:

- **It only just passes.** The weakest place is about 91 in 100 against a requirement of 90. With 128 tries at a
  place, that is a difference of one or two pickups.
- **It's simulation only.** The simulator draws flat colours. The real mat has a printed pattern, and real light and
  real motors behave differently. Nobody knows yet how well the student copes with real camera pictures.
- **Three things are assumed, not checked:** that the table is where the new measurements say (it hasn't been
  touched with the fingertip yet); that judging finger height by the robot's own estimate is the right test (the
  owner hasn't confirmed this); and that the simulated layout is close enough to the real one. The simulator doesn't
  yet model the newer tile layout made for the moved arm, or the arm's new place on its base.
- **The real robot's moving finger is cracked.** Real tests wait for a replacement part.

## What we learned

- **Check that a test can be passed before training for it.** A simple hand-written attempt answers "is the robot
  failing, or is the test impossible?" in minutes. Here it was run late and cost several hours.
- **A learning robot does exactly what it's rewarded for.** If doing nothing scores best, it does nothing. Most of the
  first day was spent making the points match what we actually wanted.
- **Teach it with what it will really have.** Giving it the robot's own height estimate, rather than the simulator's
  perfect one, was the first step that fixed the finger height.
- **Vary what changes in real life.** Friction, the camera's colours and the tiles' positions were varied from the
  start, but the table's measured height wasn't, and a re-measurement broke the robot.
- **One good test isn't proof.** Three different tests, one kept back, gave a more honest answer than one.

## What's next

1. **Show the student real pictures** (starting now). Feed it camera pictures recorded on the real robot and compare
   what it would do with what the robot actually did. No robot movement involved.
2. **Face-up tiles.** So far every tile lay face down. The owner decided the next round adds face-up tiles, whose
   printed characters the student must learn to ignore.
3. **On the real robot,** once the new finger part arrives: touch-test the table, re-check the camera, then a few
   supervised pickups before the full comparison with the current, demonstration-trained policy.
