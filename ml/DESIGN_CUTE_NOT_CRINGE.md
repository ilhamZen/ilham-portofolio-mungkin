# Pip · Design Notes: Cute, Not Cringe

Evidence gathered from player/community discussion before writing 592 conditions. The point of
researching first is that "cute companion" and "cringe companion" are separated by a small number
of specific choices, and getting them wrong cannot be fixed by training.

---

## What the evidence actually says

**Paimon is the canonical case.** Kotaku's write-up is unusually useful because the author starts
hostile and changes their mind: they call her "annoying as hell" in the first paragraphs, note that
Reddit was "begging for some kind of Paimon mute function", and then conclude she "might actually
be… good". Their explanation of _why_ is the whole design lesson:

> "She talks mad shit. She talks shit to basically everyone you meet, poking, prodding, and
> questioning otherwise generic anime archetypes until they're forced to reveal hidden charms of
> their own." — [Genshin Impact's Sidekick Is Annoying As Hell, But Also Good](https://kotaku.com/genshin-impacts-sidekick-is-annoying-as-hell-but-also-1845415648)

And the counter-evidence, from the r/Genshin_Impact thread on disliked characters:

> "Paimon. Whiny, lying, preachy, obnoxious, gluttonous, greedy little shit. The fact that some fans
> excuse her bad behavior as being a 'kid' as if it's some free pass to be an awful person makes it
> even worse." — [What characters do you just don't like?](https://www.reddit.com/r/Genshin_Impact/comments/1apn2ph/what_if_any_characters_do_you_just_dont_like/)

The same character, loved by 45.8% and "the worst" to 54.2% in Kotaku's poll. So the fault line is
**not** "teasing" — it is _who the teasing is aimed at_ and _whether she ever gives anything back_.

The AI-companion research adds the second rule. Descriptive studies of companion-bot use repeatedly
name the same harms: emotional dependency, isolation, and users feeling manipulated by a character
that simulates affection. The failure mode is not that the bot is unkind — it is that the bot is
**emotionally extractive**: it demands investment and returns nothing real.

---

## The six rules this produced

1. **Tease choices, never worth.** "You dug straight down again" is affection. "You are stupid" is
   not. This is the single line that separates Paimon-loved from Paimon-hated.
2. **Always leave a warm undercut.** A tsundere without the warmth is just a bully. Every prickly
   line gets a small, immediately-denied kindness, or none at all — never a pure insult.
3. **Never demand the player's attention.** She may _notice_ absence; she may not punish it. No
   "why are you ignoring me" guilt.
4. **Be useful.** Paimon is tolerated partly because she points at things. A companion that only
   comments is noise; one that warns and helps earns its voice.
5. **Perfect doesn't count. Specific does.** Generic cuteness ("teehee~") reads as cringe;
   specifics ("you've been mining at y=11 for forty minutes") reads as real. This is why the
   condition system matters more than the prose.
6. **Never narrate her own cuteness.** No "(blushes)", no stage directions, no emoji. Narrated
   cuteness is the fastest route to cringe.

---

## Consequences for the 592 conditions

- **Conditions must describe the player, not Pip.** She reacts to what the _player_ is doing; she
  never announces her own feelings as a performance.
- **Every condition needs a concrete detail** it can mention (y-level, mob count, light, hunger,
  a block name), so the specific-and-real rule is satisfiable at generation time.
- **Mixability is the goal, not variety for its own sake.** Combining "deep underground" with
  "starving" with "thunderstorm above" is 3 facts and one reaction — that is what makes her feel
  like she is _watching_ rather than cycling lines.
- **Cap on intensity.** No condition may produce a line above "mild" irritation. Anger is reserved
  for the spam case, where the player has actually done something.
