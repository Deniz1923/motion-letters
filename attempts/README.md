# What did not work

The goal was a task that is easy for a person and that Claude Opus 5.6 (medium effort, no tools) gets wrong more than half the time. These came first. Answers were always checked by code.

| Idea | Opus 5.6 | Code here |
|---|---|---|
| Trace wires through switches, up to 26 wires and 6 stages or 20 wires and 8 | 28/28 | `bench.py`, `wires.jsonl` |
| Follow tangled strings of one colour, up to 12 strings | 19/19 | `tangle.py`, `tangle.jsonl` |
| Spot mirror-reversed copies of a rotated shape | 6/6 | not kept |
| Say which points lie inside a winding closed curve | 6/6 | not kept |
| Find the bars that changed between two 12x12 panels | 6/6 | not kept |
| Rush Hour, up to 28 moves at best | 4/4 | not kept |
| Sokoban, up to 22 pushes at best | 4/4 | not kept |
| Follow 12 balls through 300 swaps, reversals and conditions | 4/4 | not kept |
| Shortest tour through 100 points | never matched the best known tour in 5 tries, median 4.5% longer | `tour.py`, `tour_ref.cpp`, `tour.jsonl` |

The tour was the first task Opus could not max out, but nobody measured how well people do on it, and any model that can run code could solve it.

Letters drawn with tilted bars or buried in heavy static noise were also tried, six puzzles per setting. Opus read most of them, except the noisiest bars (1/6).

## Finding the motion setting

The first motion setting sent to a person was unreadable: 15% of the dots were flipped at random in every frame, and the person got 1 of 3. Opus failed it too, so it said nothing about either. `calib.py` then showed seven settings side by side; the person got 18 of 18 on the six without heavy flipping.

An early guess was that Opus fails when there are more letters. It was wrong. More letters had also made each letter smaller on screen, and size turned out to matter more: one letter went from 11/12 to 6/12 to 2/12 as cells shrank from 10 to 7 to 5 pixels, while two letters at 10 pixels still got 9/12.

`calib.py` needs `motion.py` from the folder above; the other scripts run on their own with `uv run`.

In the three-letter human round, puzzle 1003 (RTJ) should be ignored: the J was drawn with its hook cut off and looked like an I. This was fixed before any test-set run.
