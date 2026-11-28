# Talk track (3–4 minutes)

Stand to the left of the poster. Point at the tile numbers as you go. About 550 words; it's fine to paraphrase. If time is short, skip the Hold'em paragraph and let people ask about it.

## Open: tiles 1–2 (30 s)
"I built a program that teaches itself to play poker optimally, including learning when to bluff, without anyone telling it to.

The hard part of poker is that **you can't see your opponent's cards**. In chess, minimax works because you see the whole board. In poker your best move depends on what you *believe* they hold, so the best strategy is actually random on purpose. I test on two games: Kuhn poker, three cards, where the exact answer is known, and Leduc Hold'em, six cards and two betting rounds, which is too big to solve by hand."

## The scoreboard: tile 3 (20 s)
"How do you score a poker strategy? I use **exploitability**: if a perfect opponent knew your strategy, how many chips per hand could they take off you? Zero means you're unbeatable, which is a Nash equilibrium. I compute it exactly over the whole game tree, so there's no noise in the score. Random play gives up {{ uniform_leduc }} chips a hand on Leduc."

## The idea: tiles 3–4 (40 s)
"The algorithm is **counterfactual regret minimization**. After every round, at every decision point, it asks: how much better would each action have done? Then it plays actions in proportion to that regret. In the example, holding the Jack facing a bet, folding loses 1 and calling loses 2, so folding builds up regret and the bot learns to fold. Over time the *average* strategy provably converges to a Nash equilibrium.

I implemented five versions from scratch: vanilla CFR, which walks the whole tree each iteration; CFR+ and Discounted CFR, which weight recent iterations more; and two Monte Carlo versions that sample instead of walking everything, so they're cheap but noisy."

## Baselines and trust: tile 5 (20 s)
"I compare against a self-play Q-learning agent, like we did in class, and four fixed opponents. To make sure the numbers are right, I check everything against known answers: Kuhn's exact value of −1/18, and DeepMind's OpenSpiel library, which my results match {{ openspiel_match }}."

## Results: tiles 6–8 (55 s)
"**Tile 6** is the main result. Same compute budget for everyone. {{ hero_sentence }}

**Tile 7** is my favorite. Nobody tells the bot to bluff, but with the worst card, the Jack, it learns to bet {{ j_bluff }} of the time, and with the King it bets about three times as often. That's exactly the ratio the theory says it should be.

**Tile 8**: head to head, no opponent can beat the CFR+ strategy by more than 0.00004 chips a hand, {{ h2h_sentence }}"

## Real Hold'em: tile 11 (20 s)
"And because everyone asks about real poker: **tile 11** is actual Texas Hold'em. With 10 big blinds left, the small blind's only move is to go all-in or fold. My same CFR+ code solves all 169 starting hands {{ holdem_sentence }}"

## Analysis and close: tiles 9, 10, 12 (25 s)
"Tiles 9 and 10 are the analysis Professor Amato asked for: the measured convergence rates, far better than the worst-case bound, and four ablations. The main lessons: {{ close_sentence }} Before the report I'm adding {{ next_sentence }}. Happy to take questions."
