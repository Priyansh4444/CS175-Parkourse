# What the 2 Dec final-presentation session shows (11 teams, recorded on Zoom)

## Format
- Each team got a 5-minute live slot; a TA posted "That's 5 minutes, please wrap up" in chat.
- Classmates filled in a peer review during the talks (an access code was given at the start).
- Every presenter turned their camera on so the instructor could match names to teams.

## Sections nearly every team used (probably the rubric)
1. Project overview: the problem and why it matters
2. Research and development process: what changed along the way, challenges and fixes
3. Demo videos of the agent before and after training
4. Results and analysis
5. Innovation and impact
6. Reflection and learning
7. Conclusion and next steps

## What the instructor said
- **"Don't skip the reflection part."** This was said to the Minecraft cave team, who rushed it. He wants to hear what made things work, what didn't, and the insights behind them.
- **Imitation learning:** to the 2048 team, whose heuristic beat their DQN: "you can imitate a heuristic first (imitation learning) so you don't train DQN from scratch". We did this (DAgger from the planner), and it's worth saying.
- **Results that contradict the hypothesis are fine** "as long as you learn and figure out what's going on", whether the conclusion turns out to be right or the setup needs to change.
- **"Is that a cherry-picked case or a common case?"** This was asked about a demo video. Say whether a clip is typical.
- **"Does this really generalize? If you set up the board differently, is it scalable?"** This was asked of the Minesweeper team. Generalization to new layouts is what he probes.

## What the stronger decks did
- **Headlines that state the finding.**
  - "Every RL agent finishes every lap, but none beat the built-in AI"
  - "Uniform sampling finished slightly ahead"
  - "Rules beat learning-only agents"
  - "Progress on training mazes overstated transfer"
- **Train / validate / test split** shown explicitly, with held-out tracks or mazes and results on the unseen ones.
- **Several seeds, with honest caveats:** "the gain is inside the noise", "one seed only".
- **Unexpected findings called out:** reward hacking, more training ≠ better policy, a heuristic beating RL.
- **Short "what we learned" slides**, e.g. "a higher reward did not always mean safer driving".

## What hurt
- Rushing at the end and skipping reflection.
- Dense text-wall slides.
- Videos with nothing said about how typical they are.
