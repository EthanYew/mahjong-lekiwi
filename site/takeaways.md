---
layout: default
title: "Key takeaways"
description: "Working with AI coding agents as a PM, why to play early, and deciding what is good enough."
permalink: /takeaways/
section: true
image: writeup/merge-process.png
---

## Lesson 1: Working with AI coding agents as a PM

I didn’t write the code. AI coding agents did (600+ commits, 1,300 automated tests since the late-October rebuild). My job was the PM’s job: specify what "done" means, set acceptance criteria and guardrails, and own the decisions, including which policy ships, which data counts as an exam, what "clean" means, and the rules checked before anything moves the arm.

What made it work: every hardware lesson written down as a rule the agents read before touching that code, tests that run in a simulator (software test that runs commands without the physical arm) before anything reaches the arm, and a merge queue that holds decisions for me.

{% include ig-merge-flow.html caption="This process is the product of me merging seven branches in one evening with no conflicts. Bugs still got through." %}

## Lesson 2: Play found what practice couldn’t

Early play tests revealed systemic flaws that isolated practice of individual capabilities missed. It sounds straightforward, but I caught myself putting off these tests thinking it wasn’t ready for an end-to-end test yet. Instead, I would record more and more demonstrations for the ACT policy, or annotate more and more photos for the vision model.

{% include ig-there-and-back.html %}

Testing the complete workflow early is crucial — component tests miss what only the full system reveals.

## Lesson 3: How I decided what “good enough” meant

When you’re in the thick of it, constantly recording new demonstrations and retraining models can feel like you’re constantly going in circles. Each fix reveals fresh edge cases that demand more training. Setting clear benchmark tests was crucial for measuring real progress and preventing old capabilities from breaking when adding new ones.

{% include ig-checks.html %}

The one failure I treat as unacceptable is a **silent error**: a wrong tile played with nobody noticing. An assist costs a minute. A silent error means the game I thought it won, it didn’t.
