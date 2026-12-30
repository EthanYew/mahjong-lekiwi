---
layout: default
title: "Defining what success looks like"
description: "What counts as a clean hand, and what counts as an intervention."
permalink: /success/
section: true
---

> The goal is for Robotto to play 8 "clean" hands out of 10 consecutive hands (defined below).

Before Robotto is trusted to play against people, it must first play mahjong by itself ("autonomous" play). To decide when it’s ready, I defined targets and guardrails that show the setup is robust, accurate and consistent.

- **Silent misreads are unacceptable.** The robot must never act on a tile name it got wrong without noticing.
- **A clean full hand** is the headline target. It runs from the start of the game, when Robotto registers its 13 starting tiles, to a win (or the wall running out). In it, **a person performs no more than 3 interventions to help the robot recover from failure**.

{% include ig-interventions.html %}

In an ideal world, the robot plays a hand and a person’s only job is to feed it new tiles to draw from (via the wall). Robotto doesn’t need to be *fully* autonomous, but it shouldn’t need me to stop it or keep rescuing it either.

In a home setting I relaxed the targets by working back from what failure actually costs the users: fixes are cheap for my family. “No more than 3 interventions” is a judgement call that still asks Robotto to meet a high quality bar.

<!-- DRAFT (from review, section 2): one paragraph on a trade-off decision, to add after the paragraph above or in Lesson 3 (on the Key takeaways page):
The decision I’m least sure about was shipping policy v13 as the default. In its first paired test it went 27 clean of 28 against 25 of 28 for the previous version, but with that few trials the statistics said "no difference shown". I shipped it anyway, because it picked all 28 tiles against 26, and because the alternative was weeks of extra recording to settle a question the next real hand would answer faster. I recorded that decision, the evidence and the caveat where I made it, so I could reverse it cheaply.
-->
