"""Единая точка настроек — пути и ручки качества.

Держим их здесь, а не россыпью по коду: конфигурация эксперимента (какая
модель эмбеддингов, какая гранулярность, какой вес слияния) должна меняться
в одном месте, иначе сравнивать варианты честно не получится.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / ".chroma"      # векторное хранилище сохраняется на диск сюда

EMBEDDING_PROFILES = {
    # Встроенная модель Chroma (all-MiniLM-L6-v2, 384 измерения) — англоязычная.
    "minilm": {"provider": "chroma-default"},
    # Многоязычная модель через локальную ollama (1024 измерения).
    "bge-m3": {"provider": "ollama", "model": "bge-m3"},
}
DEFAULT_PROFILE = "bge-m3"

# Гранулярность индексации: whole — тип целиком, chunked — описание и каждая
# функция отдельным чанком. При chunked работает small-to-big: ищем по чанкам,
# а возвращаем документ-родитель целиком.
GRANULARITIES = ("whole", "chunked")
DEFAULT_GRANULARITY = "chunked"

# Вес семантического ранкера зависит от ПАРЫ (модель, гранулярность), потому
# что оба фактора меняют его силу. Значения подобраны разверткой
# (sweep.py <профиль> <гранулярность>), берётся устойчивое плато, а не
# одиночный пик: на 22 примерах пик почти наверняка подгонка под шум.
# Показательно, что на whole семантику приходится глушить (0.3), а на chunked
# ей полагается равный вес: короткий фокусный чанк она понимает куда лучше,
# чем большой однородный документ.
SEMANTIC_WEIGHTS = {
    ("minilm", "whole"): 0.4,
    ("minilm", "chunked"): 1.0,
    ("bge-m3", "whole"): 0.3,
    ("bge-m3", "chunked"): 1.0,
}
LEXICAL_WEIGHT = 1.0               # опорный вес BM25, семантика взвешивается относительно него


def collection_name(profile: str, granularity: str) -> str:
    """Каждая комбинация живёт в своей коллекции, чтобы сравнивать их рядом."""
    return f"mbti_{profile.replace('-', '_')}_{granularity}"


def semantic_weight(profile: str, granularity: str) -> float:
    return SEMANTIC_WEIGHTS[(profile, granularity)]


TOP_K = 3                          # сколько документов возвращает ретривал


# Профили генерации. Устроены так же, как профили эмбеддингов: код выше не
# знает, кто отвечает — локальная модель или облачный API. Смена провайдера
# должна быть правкой конфига, а не переписыванием конвейера.
# temperature низкая: в справочной задаче нам нужна точность, а не фантазия.
GENERATION_PROFILES = {
    "local": {
        "provider": "ollama",
        "model": "qwen2.5:7b",
        "temperature": 0.2,
    },
    # Пример облачного провайдера. Ключ берётся из переменной окружения,
    # в код и в git не попадает никогда.
    "deepseek": {
        "provider": "openai-compatible",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0.2,
    },
}
DEFAULT_GENERATION = "local"

# Какой системный промпт используем (варианты — в prompts.py).
DEFAULT_PROMPT = "strict"


# --- Claude в групповом чате -------------------------------------------------------
# Бот отвечает через Claude API, когда его зовут в чате друзей (@бот или ответом
# на его сообщение), и читает психологические профили компании. Без ключа или
# без CHAT_ID функция выключена целиком: справочник и тесты работают как раньше.
import os  # noqa: E402

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY") or None
AI_CHAT_ID = int(os.environ["AI_CHAT_ID"]) if os.getenv("AI_CHAT_ID") else None
AI_MODEL = os.getenv("AI_MODEL", "claude-sonnet-5-5")
AI_EFFORT = os.getenv("AI_EFFORT", "medium")
# Цены, $ за миллион токенов (вход, выход). Берутся по модели, чтобы смена
# AI_MODEL не оставила дневную планку считаться по чужому прайсу; для модели
# не из списка их надо задать явно — иначе бот не стартует.
_PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}
_price = _PRICES.get(AI_MODEL)
AI_PRICE_IN = float(os.getenv("AI_PRICE_IN") or _price[0])
AI_PRICE_OUT = float(os.getenv("AI_PRICE_OUT") or _price[1])
# Две защиты от разных рисков: лимит на человека — от одного шутника,
# планка в долларах — от всей компании сразу. Сутки считаются по AI_TIMEZONE.
AI_DAILY_USD = float(os.getenv("AI_DAILY_USD", "3"))
AI_USER_DAILY = int(os.getenv("AI_USER_DAILY", "15"))
AI_TIMEZONE = os.getenv("AI_TIMEZONE", "Asia/Novosibirsk")
# Сколько последних сообщений чата видит Claude. Хранятся только в памяти.
AI_CONTEXT_MESSAGES = int(os.getenv("AI_CONTEXT_MESSAGES", "30"))

# Профили людей — личные данные: лежат вне git (private/ в .gitignore),
# на сервер копируются отдельно. Состав — people.json в той же папке.
PEOPLE_DIR = Path(os.getenv("PEOPLE_DIR", ROOT / "private" / "people"))
AI_USAGE_DB = Path(os.getenv("AI_USAGE_DB", ROOT / "private" / "claude_usage.sqlite"))
