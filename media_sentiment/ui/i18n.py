"""Ukrainian user-interface vocabulary. Internal keys (aspect names, labels, model kinds) stay English so that stored
data, tests and APIs are unaffected; everything shown to the user goes through these maps."""
from __future__ import annotations

import math

# ----------------------------------------------------------------------------- navigation
PAGES: dict[str, str] = {
    "home": ":material/home: Головна",
    "import": ":material/download: Завантаження відгуків",
    "datasets": ":material/database: Набори даних",
    "results": ":material/insights: Результати аналізу",
    "compare": ":material/compare_arrows: Порівняння ігор",
    "single": ":material/rate_review: Перевірка відгуку",
    "experiments": ":material/science: Експерименти",
    "models": ":material/model_training: Навчання моделей",
    "annotation": ":material/edit_note: Ручна розмітка",
}
PAGE_TITLES = {k: v.split(": ", 1)[1] for k, v in PAGES.items()}

# ----------------------------------------------------------------------------- labels
SENTIMENT = {"Positive": "Позитивний", "Negative": "Негативний", "Neutral": "Нейтральний", "Uncertain": "Невизначено",
             "Unsupported": "Не підтримується", "Mixed": "Змішаний", "Unclear": "Незрозуміло",
             "Mixed / neutral": "Змішаний / нейтральний"}
SENTIMENT_PLURAL = {"Positive": "Позитивні", "Negative": "Негативні", "Neutral": "Нейтральні", "Uncertain": "Невизначені",
                    "Unsupported": "Не підтримуються"}
ASPECTS = {
    "Graphics & Visuals": "Графіка та візуал", "Gameplay & Mechanics": "Геймплей і механіки",
    "Story & Narrative": "Сюжет і наратив", "Technical Performance": "Технічна продуктивність",
    "Bugs & Stability": "Баги та стабільність", "Audio & Soundtrack": "Звук і саундтрек",
    "Controls & UI": "Керування та інтерфейс", "Multiplayer & Networking": "Мультиплеєр і мережа",
    "Content & Replayability": "Контент і реіграбельність", "Price & Monetization": "Ціна та монетизація",
    "Acting & Performances": "Акторська гра", "Direction": "Режисура", "Cinematography & Visuals": "Операторська робота",
    "Plot & Narrative": "Сюжет", "Editing & Pacing": "Монтаж і темп", "Soundtrack & Sound": "Музика і звук",
    # benchmark (E2) aspects
    "Story": "Сюжет", "Gameplay": "Геймплей", "Visual": "Візуал", "Audio": "Звук", "Technical": "Технічні",
    "Price": "Ціна", "Recommended": "Рекомендація", "Suggestion": "Пропозиції",
}
PROFILES = {"Video games": "Відеоігри", "Movies / TV": "Фільми / серіали", "none": "без аспектів", "Other": "Інше"}
MODEL_SHORT = {"logreg": "Logistic Regression", "nb": "Naive Bayes", "rf": "Random Forest", "svm_cal": "Linear SVM",
               "majority": "Мажоритарний клас"}
MODEL_NAME = {"Logistic Regression (TF-IDF)": "Logistic Regression", "Multinomial Naive Bayes (TF-IDF)": "Naive Bayes",
              "Random Forest (TF-IDF)": "Random Forest", "Calibrated Linear SVM (TF-IDF)": "Linear SVM",
              "Majority baseline": "Мажоритарний клас"}
SPLIT = {"random": "Випадковий поділ", "logo": "Нова гра (leave-one-game-out)"}
SOURCE = {"steam_api": "Steam", "file_import": "Файл", "csv": "Файл"}
STATUS = {
    "ok": "Текст придатний для аналізу.",
    "empty": "Відгук порожній.",
    "no_letters": "Відгук не містить літер (лише цифри, знаки або символи).",
    "unknown_vocabulary": "Жодного слова відгуку немає у словнику моделі, тому прогноз неможливий.",
    "too_short": "Відгук закороткий для класифікації.",
}
EXCLUSION = {"raw": "Отримано", "empty": "Порожні", "unprocessable": "Без літер", "too_short": "Закороткі (< 5 слів)",
             "not_english_heuristic": "Не англійською", "duplicate_text": "Дублікати", "missing_label": "Без мітки",
             "kept": "Залишено", "game": "Гра"}
OVERALL = {"Positive": "Позитивний", "Negative": "Негативний", "Mixed": "Змішаний", "Neutral": "Нейтральний",
           "Unclear": "Незрозуміло"}


def aspect(a: str) -> str:
    return ASPECTS.get(a, a)


def sentiment(s: str) -> str:
    return SENTIMENT.get(s, s)


def model(name: str) -> str:
    return MODEL_NAME.get(name, MODEL_SHORT.get(name, name))


# ----------------------------------------------------------------------------- number formatting (Ukrainian style)
def _bad(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except TypeError:
        return True


def num(x, d: int = 0) -> str:
    """4266 -> '4 266'; 0.8421 (d=3) -> '0,842'."""
    if _bad(x):
        return "–"
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def pct(x, d: int = 1) -> str:
    """0.845 -> '84,5 %'."""
    if _bad(x):
        return "–"
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"


def ci(lo, hi, d: int = 0) -> str:
    if _bad(lo) or _bad(hi):
        return "–"
    return f"{pct(lo, d)} – {pct(hi, d)}"


def plural(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian plural: 1 відгук, 2 відгуки, 5 відгуків."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def reviews(n: int) -> str:
    return f"{num(n)} {plural(n, 'відгук', 'відгуки', 'відгуків')}"
