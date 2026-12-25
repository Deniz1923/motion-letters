# Motion Letters

Eight frames of black and white noise. Each frame alone is random. Play them, and a large letter appears, because the dots inside it drift right while the rest drift left.

A person read 30 out of 30, at a median of 1.8 seconds each. The best model tested read 17.

**[Try it in your browser](https://deniz1923.github.io/motion-letters/)**: ten letters, and after each one you see what the models said. **Warning: it flickers fast. Do not open it if you have photosensitive epilepsy.**

[![One frame of noise next to the words: there is a letter in here](docs/preview.png)](https://deniz1923.github.io/motion-letters/)

## Results

Also on [Kaggle](https://www.kaggle.com/benchmarks/tasks/deniz1923/motion-letters) and [Hugging Face](https://huggingface.co/datasets/Deniz1923/motion-letters).

The same 30 puzzles for everyone, one answer per puzzle. There are 17 possible letters, so guessing gets about 6%.

| | Correct | 95% interval | Run through |
|---|---|---|---|
| Human (one person, the author) | 30/30 (100%) | 89-100% | browser, animated |
| GPT-6.3 Astra | 17/30 (57%) | 39-73% | Codex CLI |
| GPT-6.3 Astra | 12/25 (48%) | 30-67% | Kaggle; 5 puzzles got no response (quota) and are not counted |
| Claude Opus 5.6 | 11/30 (37%) | 22-54% | Claude Code |
| Claude Opus 5.5 | 4/30 (13%) | 5-30% | Kaggle |
| Claude Haiku 5.5 | 3/30 (10%) | 3-26% | Kaggle |
| GPT-6 Luna | 2/30 (7%) | 2-21% | Kaggle |
| Grok 4.7 | 2/30 (7%) | 2-21% | Kaggle |
| Gemini 3.8 Flash | 1/30 (3%) | 1-17% | Kaggle |

Four Kaggle models ran twice because the task was updated; the table shows the second run. The first gave Haiku 1/30, Luna 2/30, Grok 2/30 and Gemini 1/30. Gemma 4 31B was started too but had not finished, so it is left out.

All models ran at medium reasoning effort and could not run code. With 30 puzzles, only large gaps mean anything: Astra against Opus 5.6 is not settled.

## What this does not show

- **It is not a new idea.** [SpookyBench](https://arxiv.org/abs/2505.24867) (Upadhyay et al., CVPR 2026) hides text and shapes in the same kind of opposing noise. It reports over 98% for humans and 0% for every video model it tested. What is added here is a small, code-scored set on which some current models get partway.
- **Models saw 8 still images, not a video.** The person saw them looping at 10 frames per second. This says nothing about models that take video.
- **One person is not a human baseline.** That person had also practised on other settings of the same task.
- **The difficulty was picked using Opus 5.6.** Several sizes were tried, and this one was kept because Opus landed near 30%. On 12 other puzzles at this size it got 2.
- **Size does not affect all models the same way.** At twice the size, Opus 5.6 got 11/12 and Astra got 4/12.
- **It is easy with code.** A few lines comparing neighbouring frames recover the letter (see `test` in `motion.py`), so results only count with tools off.
- **"Medium" differs between routes.** Opus 5.5 on Kaggle wrote about 550 tokens per puzzle, Opus 5.6 in Claude Code about 2,100.
- **In Codex, Astra kept trying a code tool that was switched off.** Every attempt failed in the three runs inspected. This may have cost it some points.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a logged-in Claude Code or Codex CLI. This uses your own plan.

```sh
uv run motion.py test
uv run motion.py run --cells 40 --px 5 --count 30 --seed 3000 --model opus
uv run motion.py run --cells 40 --px 5 --count 30 --seed 3000 --model gpt-6.3-astra
uv run motion.py score
uv run motion.py page --cells 40 --px 5 --count 30 --seed 3000   # human test page
```

Use a new `--seed` for puzzles nobody has seen.

## Files

- `data/`: the 30 puzzles with answers, as shown to the models
- `human_results.jsonl`: the human answers, including practice rounds
- `motion.jsonl`: every answer from Claude Code and Codex, including the tuning runs at other settings
- `kaggle_results.jsonl`: every kept answer from Kaggle
- `motion.py`, `models.py`: generator, scoring, model calls
- `make_kaggle.py`, `kaggle_template.py`, `kaggle_task.py`: the Kaggle version
- `make_dataset.py`: writes `data/`
- `make_page.py`, `page_template.html`, `docs/`: the browser demo
- `attempts/`: nine ideas that did not work, and why

Code and data are under the MIT license. The bundled DejaVu font has its own (`DejaVu-LICENSE.txt`).
