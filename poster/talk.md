# Talk track (3–4 minutes)

Stand to the left of the poster. Point at the tile numbers as you go. About 580 spoken words, under 4 minutes; it's fine to paraphrase. If time is short, skip the Hold'em paragraph and let people ask about it.

## Open: tiles 1–2 (30 s)
"I built a program that teaches itself to play poker optimally, including learning when to bluff, without anyone telling it to.

The hard part of poker is that **you can't see your opponent's cards**. In chess, minimax works because you see the whole board. In poker your best move depends on what you *believe* they hold, so the best strategy is actually random on purpose. I test on two games: Kuhn poker, three cards, where the exact answer is known, and Leduc Hold'em, six cards and two betting rounds, which is too big to solve by hand."

## The scoreboard: tile 3 (20 s)
"How do you score a poker strategy? I use **exploitability**: if a perfect opponent knew your strategy, how many chips per hand could they take off you? Zero means you're unbeatable, which is a Nash equilibrium. I compute it exactly, so there's no noise. Random play gives up 2.37 chips a hand on Leduc."

## The idea: tiles 3–4 (40 s)
"The algorithm is **counterfactual regret minimization**. After every round, at every decision point, it asks: how much better would each action have done? Then it plays actions in proportion to that regret. In the example, holding the Jack facing a bet, folding loses 1 and calling loses 2, so folding builds up regret and the bot learns to fold. Over time the *average* strategy provably converges to a Nash equilibrium.

I implemented five versions from scratch: vanilla CFR, which walks the tree every iteration; CFR+ and Discounted CFR, which weight recent iterations more; and two Monte Carlo versions that sample, so they're cheap but noisy."

## Baselines and trust: tile 5 (20 s)
"I compare against a self-play Q-learning agent, like we did in class, and four fixed opponents. Everything is checked against known answers: Kuhn's exact value of −1/18, and DeepMind's OpenSpiel library, which my results match to about 11 decimal places."

## Results: tiles 6–8 (55 s)
"**Tile 6** is the main result. Same compute budget for everyone. CFR+ and Discounted CFR reach 4.0×10⁻⁵ and 1.9×10⁻⁵ chips per hand, about 115 and 250 times lower than vanilla CFR. Monte Carlo CFR is the best method early on, but its sampling noise slows it down, and Q-learning stalls around 0.7.

**Tile 7** is my favorite. Nobody tells the bot to bluff, but with the worst card, the Jack, it learns to bet 20% of the time, and with the King about three times as often: exactly the ratio theory predicts.

**Tile 8**: head to head, no opponent can beat the CFR+ strategy by more than 0.00004 chips a hand, and it beats the rule-based player by +0.08 chips a hand. A strategy tailored to exploit that player wins +0.97, but is itself 2.2 chips a hand exploitable, so Nash is the safe choice when you don't know your opponent."

## Analysis: tiles 9–10 (15 s)
"Tiles 9 and 10 are the analysis: measured convergence rates, far better than the worst-case bound, and four ablations of the design choices."

## Scaling up: tile 11 (20 s)
"**Tile 11** scales up to two simplified Texas Hold'em games. Restrict the small blind to all-in or fold at 10 big blinds, a standard short-stack simplification, and my CFR+ code shoves 58% of hands, within 2.5 points of published Nash charts. In limit Hold'em to the flop it beats a hand-strength player by about 7 big blinds per 100 hands."

## Close: tile 12 (15 s)
"The main lessons: regret minimization works where plain RL fails, smarter weighting matters most at this scale, and validating the scorer first is what makes the results trustworthy. Before the report I'm adding finer Hold'em abstractions with a local-best-response estimate, and a scale-up study. Happy to take questions."