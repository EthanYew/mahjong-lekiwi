---
layout: default
title: "System architecture (how it works)"
description: "The six steps of a turn, the three core concepts behind them, and what I built."
permalink: /how-it-works/
section: true
image: writeup/architecture.png
---

## Dissecting a turn, step by step

Robotto must complete **six key steps** every turn in the game to reach a winning hand. Underpinning each step are **three core concepts** outlined below:

{% include ig-kinds.html %}

> The pattern I took from this is to use fixed rules where the world is predictable, and learning where it is not. Finding that boundary took a few attempts.

{% include turn-steps.html %}

{% include youtube.html id="Ba6jArcnLAQ" caption="Video of how the robot plays a turn in the mahjong game" %}

---

So how does Robotto actually figure out which steps to perform and how to execute them? To play the game, some hardware is required:

{% include ig-architecture.html %}
