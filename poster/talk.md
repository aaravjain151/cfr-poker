# Talk track (3–4 minutes)

Stand to the left of the poster. Point at the tile numbers as you go. About 550 words; it's fine to paraphrase. If time is short, skip the Hold'em paragraph and let people ask about it.

## Open: tiles 1–2 (30 s)
"I built a program that teaches itself to play poker optimally, including learning when to bluff, without anyone telling it to.

The hard part of poker is that **you can't see your opponent's cards**. In chess, minimax works because you see the whole board. In poker your best move depends on what you *believe* they hold, so the best strategy is actually random on purpose. I test on two games: Kuhn poker, three cards, where the exact answer is known, and Leduc Hold'em, six cards and two betting rounds, which is too big to solve by hand."

## The scoreboard: tile 3 (25 s)
"How do you score a poker strategy? I use **exploitability**: if a perfect opponent knew your strategy, how many chips per hand could they take off you? Zero means you're unbeatable, which is a Nash equilibrium. I compute it exactly over the whole game tree, so there's no noise in the score. Random play gives up 2.37 chips a hand on Leduc."

## The idea: tiles 4–5 (45 s)
"The algorithm is **counterfactual regret minimization**. After every round, at every decision point, it asks: how much better would each action have done? Then it plays actions in proportion to that regret. In the example, holding the Jack facing a bet, folding loses 1 and calling loses 2, so folding builds up regret and the bot learns to fold. Over time the *average* strategy provably converges to a Nash equilibrium.

I implemented five versions from scratch: vanilla CFR, which walks the whole tree each iteration; CFR+ and Discounted CFR, which weight recent iterations more; and two Monte Carlo versions that sample instead of walking everything, so they're cheap but noisy."

## Baselines and trust: tile 6 (25 s)
"I compare against a self-play Q-learning agent, like we did in class, and four fixed opponents. To make sure the numbers are right, I check everything against known answers: Kuhn's exact value of −1/18, and DeepMind's OpenSpiel library, which my results match to about 13 decimal places."

## Results: tiles 7–9 (60 s)
"**Tile 7** is the main result. Same compute budget for everyone. CFR+ and Discounted CFR reach 4.0×10⁻⁵ and 1.9×10⁻⁵ chips per hand; vanilla CFR gets to 4.6×10⁻³. Monte Carlo CFR starts fastest but its noise catches up with it, and Q-learning never gets below 0.69.

**Tile 8** is my favorite. Nobody tells the bot to bluff, but with the worst card, the Jack, it learns to bet 20% of the time, and with the King it bets about three times as often. That's exactly the ratio the theory says it should be.

**Tile 9**: head to head, the Nash strategy never loses on average against anyone, and it beats the always-raise maniac by +0.33 chips a hand. A strategy tailored to exploit that maniac wins +2.37, but is itself 2.1 chips/hand exploitable, so Nash is the safe choice when you don't know your opponent."

## Real Hold'em: tile 11 (20 s)
"And because everyone asks about real poker: **tile 11** is actual Texas Hold'em. With 10 big blinds left, the small blind's only move is to go all-in or fold. My same CFR+ code solves all 169 starting hands "

## Close: tiles 10 and 12 (20 s)
"The main lessons: regret minimization works where plain RL fails, CFR+ is the practical winner at this scale, and validating the scorer first is what makes the results trustworthy. Before the report I'm adding a scale-up study on bigger decks and a few ablations. Happy to take questions."