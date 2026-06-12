# IPL Powerplay Score Predictor

Predicts the final Powerplay (6-over) score from just the first 3 overs of ball-by-ball data. Course project for EE3111.

---

## How it works

Three stages:

### 1. OLS

Linear regression fit on 413 IPL matches (2020–2025). Four features from overs 1–3:

```
score = 1.8214×runs_off_bat + 1.0428×dots − 1.8753×boundaries + 1.2956×extras + 7.4721
```

### 2. Wicket penalty

OLS handles wickets poorly as a linear feature (tried an exponential term, didn't generalise, dropped it). Post-hoc rule instead:

- 0–1 wickets: nothing
- 2+ wickets: subtract `(wickets − 1) × 4`

### 3. Momentum adjustment

If overs go strictly up (o1 < o2 < o3) or strictly down (o1 > o2 > o3) with a spread of 4+ runs:

**Going up:**
- 0 wickets → +6
- 1 wicket in first 9 balls → +6
- 1 wicket in balls 10–14 → +4
- 3+ wickets → −2
- anything else → no change

**Going down:**
- 0 wickets → −6
- 1 wicket early (≤ ball 9) → −6
- 1 wicket mid (balls 10–14) → −4
- 2+ wickets → −6

Anything non-monotone gets no adjustment.

---

## Usage

```python
from IPL_PP import predict

score = predict(match_data, ball_by_ball_csv_string)
```

Input CSV needs: `ball`, `runs_off_bat`, `extras`, `wicket_type` — optionally `wides` and `innings`. Only innings 1, only balls < 3.0 are used.

---

## Notes

- Wickets ended up being the dominant signal by a lot, which is why they got their own penalty layer rather than staying in OLS
- The momentum tree patches the cases where OLS overshoots a collapsing innings or undershoots an accelerating one
