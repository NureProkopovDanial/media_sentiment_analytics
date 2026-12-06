# Внутрішні ключі (аспекти, мітки, моделі) лишаються англійськими – від них залежать дані, тести й API;
# користувачеві все показується через ці словники.
from __future__ import annotations

import math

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

SENTIMENT = {"Positive": "Позитивний", "Negative": "Негативний", "Neutral": "Нейтральний", "Uncertain": "Невизначено",
             "Unsupported": "Непридатний", "Mixed": "Змішаний", "Unclear": "Незрозуміло",
             "Mixed / neutral": "Змішаний / нейтральний"}
SENTIMENT_PLURAL = {"Positive": "Позитивні", "Negative": "Негативні", "Neutral": "Нейтральні", "Uncertain": "Невизначені",
                    "Unsupported": "Непридатні"}
ASPECTS = {
    "Graphics & Visuals": "Графіка та візуал", "Gameplay & Mechanics": "Геймплей і механіки",
    "Story & Narrative": "Сюжет і наратив", "Technical Performance": "Технічна продуктивність",
    "Bugs & Stability": "Баги та стабільність", "Audio & Soundtrack": "Звук і саундтрек",
    "Controls & UI": "Керування та інтерфейс", "Multiplayer & Networking": "Мультиплеєр і мережа",
    "Content & Replayability": "Контент і реіграбельність", "Price & Monetization": "Ціна та монетизація",
    "Acting & Performances": "Акторська гра", "Direction": "Режисура", "Cinematography & Visuals": "Операторська робота",
    "Plot & Narrative": "Сюжет", "Editing & Pacing": "Монтаж і темп", "Soundtrack & Sound": "Музика і звук",
    # аспекти еталона E2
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


def _bad(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except TypeError:
        return True


def num(x, d: int = 0) -> str:
    if _bad(x):
        return "–"
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def pct(x, d: int = 1) -> str:
    if _bad(x):
        return "–"
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"


def ci(lo, hi, d: int = 0) -> str:
    if _bad(lo) or _bad(hi):
        return "–"
    return f"{pct(lo, d)} – {pct(hi, d)}"


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def reviews(n: int) -> str:
    return f"{num(n)} {plural(n, 'відгук', 'відгуки', 'відгуків')}"


STEAM_SCORE = {"Overwhelmingly Positive": "Переважно позитивні (дуже)", "Very Positive": "Дуже позитивні",
               "Positive": "Позитивні", "Mostly Positive": "Здебільшого позитивні", "Mixed": "Змішані",
               "Mostly Negative": "Здебільшого негативні", "Negative": "Негативні", "Very Negative": "Дуже негативні",
               "Overwhelmingly Negative": "Переважно негативні (дуже)"}
GENRES = {"CRPG (story-driven)": "Сюжетна CRPG", "City-building strategy": "Містобудівна стратегія",
          "Competitive shooter (F2P, multiplayer)": "Змагальний шутер (F2P, мультиплеєр)",
          "Action RPG (open world)": "Action RPG (відкритий світ)", "Sports (annual, monetised)": "Спортивна (щорічна, з монетизацією)",
          "Roguelike action (indie)": "Roguelike-екшн (інді)", "Farming / life sim (indie)": "Фермерський симулятор (інді)",
          "Action RPG (space)": "Action RPG (космос)"}


def steam_score(s) -> str:
    if not isinstance(s, str) or not s:
        return "–"
    return STEAM_SCORE.get(s, s)


def genre(g) -> str:
    return GENRES.get(g, g) if isinstance(g, str) else g


def terms(n: int) -> str:
    return f"{n} {plural(n, 'ігровий термін', 'ігрові терміни', 'ігрових термінів')}"


def scorer(s) -> str:
    """Назва рушія тональності з правильною формою слова «термін» (у старих запусках збережено «31 ігрових термінів»)."""
    import re
    if not isinstance(s, str):
        return "—"
    return re.sub(r"(\d+) ігрових термінів", lambda m: terms(int(m.group(1))), s)


def method_e2(m) -> str:
    """Назва методу E2 для показу: без внутрішніх номерів версій системи."""
    if not isinstance(m, str):
        return m
    return (m.replace("Dictionary", "Словник").replace(" (v3.0)", " (базовий)").replace(" (v3.1)", " (уточнений)")
             .replace("trained on", "навчена на"))
