---
layout: default
title: "MahjongBot: teaching a robot arm to play mahjong with my family"
description: "How I trained a low-cost SO-101 robot arm to play mahjong (mostly) by itself, so my family can play with it."
image: writeup/grandparents.jpg
hero: true
eyebrow: "A robot arm · a family table · 2026"
pills: ["Autonomy: supervised", "Stage: internal test"]
---

## The short version
I’m Ethan, a product manager in Sydney. In five months, on a career break, I took a low-cost, open-source robot arm (SO-101) from nothing to winning full hands of mahjong unattended, and wrote the acceptance criteria that decide when it's safe to play with people. I'm building this with my family in mind. My grandparents play mahjong with us once a year when they visit from Malaysia. The goal is that a robot player can fill the empty seat the other 300+ days they're not physically with us. This is the first of several projects to learn robotics by doing and move my career into physical AI.


<!-- DRAFT (from review, section 2): optional short section to add right after "Why mahjong", about who it is for and what failure costs them:
## Who it’s for, and what failure costs them
The users are my grandparents, in their [age/80s?], who are not going to debug a robot. For them, a robot that stalls is mildly annoying, but a robot that quietly plays the wrong tile means the game they think they won, they didn’t. That asymmetry shaped every target below: fixes by a family member are cheap, silent errors are not, so I allow a few interventions per hand but zero unnoticed mistakes.
-->

**How it works, in brief:** The arm is steered by two kinds of software. A **vision model** looks through cameras to find and name tiles. A **policy**, a neural network trained on recorded examples of me doing the task, controls the arm’s movements to pick a tile up. Scripts handle the rest. Every new version of either one is a candidate I have to test before trusting it.

**Where it stands, 20 November 2026:** Robotto has won 2 full face-down hands cleanly, one of them unattended (17 and 19 November). A third attempt on 20 November stopped after 3 turns. It hasn’t played with a person yet. That starts once **8 of 10 consecutive face-down hands are clean: no silent errors, and no more than 3 interventions each**.

{% include youtube.html id="2sP834I__1Y" anchor="hero-video" caption="The robot playing a face-down hand to a win, unattended (19 November)" %}

{% include stats.html %}

## Contents

{% include contents.html %}

## Closing thoughts and links

Coming from SaaS, this gave me a real appreciation for what it takes to make even a simple robotics demo reliable. I’m looking for product roles in robotics. If you build robots or play mahjong, I’d love to hear from you.

<!-- DRAFT (from review, section 2): sharper closing ask:
I’m looking for product roles in robotics, especially robots that work alongside people at home or in care. [If tailored: name the company and one sentence on why, e.g. what about their product connects to a grandparent sitting down to play a game.] If you build robots or play mahjong, I’d love to hear from you.
-->

- **Repo**: [mahjong-lekiwi](https://github.com/EthanYew/mahjong-lekiwi)
- **LinkedIn:** [https://www.linkedin.com/in/ethan-yew/](https://www.linkedin.com/in/ethan-yew/)
