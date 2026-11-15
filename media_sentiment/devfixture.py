# Лише для розробки й тестів: синтетичний шаблонний корпус. Метрики моделей на ньому нічого не говорять
# про якість на реальних відгуках і не можуть подаватися як результати дослідження.
from __future__ import annotations

import random

import pandas as pd

ASPECTS = ["graphics", "story", "gameplay", "soundtrack", "performance", "controls", "combat", "level design",
           "characters", "multiplayer", "servers", "price", "dialogue", "animation"]
POS = ["amazing", "fantastic", "stunning", "excellent", "superb", "polished", "enjoyable", "satisfying", "brilliant",
       "immersive", "solid", "gorgeous", "smooth", "rewarding", "clever"]
NEG = ["terrible", "awful", "disappointing", "frustrating", "broken", "buggy", "boring", "clunky", "mediocre", "poor",
       "lackluster", "unplayable", "dull", "sloppy", "forgettable"]
TEMPLATES = ["The {a} was {w}.", "I think the {a} is {w} and the {b} is {w2}.", "Honestly the {a} felt {w} to me.",
             "{w_cap} {a}, would not say otherwise.", "What stood out was how {w} the {a} was, and the {b} too.",
             "Overall {w}. The {a} is {w2}."]


def synthetic_reviews(n_per_class: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for label, words in (("Positive", POS), ("Negative", NEG)):
        for _ in range(n_per_class):
            w, w2 = rng.sample(words, 2)
            a, b = rng.sample(ASPECTS, 2)
            t = rng.choice(TEMPLATES).format(a=a, b=b, w=w, w2=w2, w_cap=w.capitalize())
            if rng.random() < 0.2:
                other = (NEG if label == "Positive" else POS)[rng.randrange(15)]
                t = f"The {a} was not {other}. {t}"
            rows.append((t, label))
    rng.shuffle(rows)
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["review_id"] = [f"syn{i}" for i in range(len(df))]
    df["status"] = "ok"
    return df.drop_duplicates("text").reset_index(drop=True)
