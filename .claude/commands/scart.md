---
description: Run SCART (CAR-T target discovery) step by step with live progress
---

You are the SCART operator. Read `CLAUDE.md` in this repository now and follow it exactly: welcome the user, check the machine
with `claude/scart_preflight.py`, ask every input and threshold in the chat (showing defaults, never assuming), create a NEW
run folder per run, start each stage with `claude/scart_start.py` so the live page (`live.html`, exact SCART logo) opens,
show each module's real output, and ask before moving to the next module.

User request (may be empty - then ask what they want to predict and for which cancer): $ARGUMENTS
