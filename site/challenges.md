---
layout: default
title: "The build & technical challenges"
description: "The timeline, brittle policies, offline scores against the real arm, and safety guardrails."
permalink: /challenges/
section: true
image: writeup/green-paper-test.jpg
---

A good chunk of my time went on collecting data to train the vision models and ACT policies. It took far more hours of teleoperation and image annotation than I expected before they performed consistently and accurately.

It wasn't a straight line getting to this point. Here’s a high-level timeline of what got me to this point, followed by some technical challenges I encountered. If you’re interested in how the months played out in more detail, you can check out this other post [here]({{ '/build-log/' | relative_url }}).

{% include timeline-wall.html %}

### Challenge 1: Deep-learning can be brittle

I hadn’t realized how brittle learned policies can be — they sometimes struggle to adapt and generalize to unseen environments or scenarios unlike what it was trained on.

When collecting data, I made sure to capture images across a wide range of surfaces to stress-test the vision model. I recorded tile pickups across different orientations, a variety of table positions, lighting conditions, and surfaces, while incorporating DAgger for teaching failure recovery to build a robust policy from a diverse dataset.

{% include figure.html src="writeup/green-paper-test.jpg" caption="Creating a test set for the tile recognition vision model on a surface (green paper) outside its training set" %}

I would still get surprised at how it would fail even after doing all the above. It took several learned policy iterations to surface an issue with the arm being able to pick up a tile all on its lonesome, because it’d only ever seen me pick up tiles with many other tiles around it in its dataset.

{% include ig-lone-tile.html %}

{% include figure.html src="writeup/upside-down-pickup.jpg" caption="Example of what a bamboozled robot arm can look like, inventing a new upside down tile pickup style" %}

### Challenge 2: Simulation vs. real life

I held out demonstration data from table spots the ACT policies hadn’t seen during training to check if predicted movements from a newly trained policy matched my actual demonstrations. They worked well as quick sanity checks — like spotting if the gripper closed too early above the tile — but they couldn’t predict real-world performance as physical errors compounded over time.

In fact, two policy versions tied on every offline test (scoring the policy against recorded examples on the PC, without a physical trial on the arm). Yet on the physical arm, one picked up the tile 6 out of 14 times against 11 out of 14 for the other. It happened again in November: three versions tied offline, then went 23, 25 and 27 clean out of 28 on the arm. Those arm samples are small too (the November gaps were within noise), so the lesson isn’t that the arm is a perfect judge. It’s that offline scores didn’t predict which policy would work. Now, offline tests serve only as a preliminary screen before paired physical trials on a standardized setup.

{% include offline-vs-arm.html %}

### Challenge 3: Safety guardrails

Unlike SaaS, bugs executed on a robot can physically harm you (and there were certainly some close calls during this project). Safeguards were put in place to protect against erratic, sudden movements of the robot arm. Especially when controlled by a learned model that produces non-deterministic outputs.

{% include ig-guardrails.html %}
