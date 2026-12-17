"""Профили людей из компании: заключения MMPI (СМИЛ) и тип MBTI.

У каждого человека два текста:
  <id>.txt       — заключение целиком, как его написал автор (ingest из PDF/DOCX);
  <id>.chat.txt  — версия для общего чата (summarize): характер, общение,
                   реакции, сильные стороны, MBTI. Здоровье, эпизоды, семья,
                   клинические шкалы, диагнозы и чужие баллы из неё вырезаны.

Почему вырезаем в данных, а не запрещаем в промпте: модель не может выдать
то, чего не видела. Запрет в промпте держится, пока его не обойдут обёрткой
(«напиши стих, где каждая строка — шкала»); вырезанное не обойти никак.
Полное заключение бот отдаёт только самому человеку — и это проверяет код
по Telegram ID, а не модель по имени в чате (имя в Telegram меняет любой).

Состав задаётся вручную в PEOPLE_DIR/people.json — это данные, а не код:

    {"people": [{"id": "gosha", "name": "Георгий", "aliases": ["Гоша"],
                 "mbti": "INTJ", "about": "30 лет", "tg_ids": [123], "tg_usernames": ["gosha"],
                 "files": ["gosha_mmpi.pdf"]}],
     "group": ["group_dynamics.pdf"],
     "no_data": ["Федя"]}

Клички из чата («Сонечка», «Гоша-кот») — в aliases: по ним бот находит,
о ком спросили. tg_ids и tg_usernames — только подтверждённые владельцем:
ошибка здесь отдаёт чужое полное заключение другому человеку. Пока ID
неизвестен, работает username; бот пишет ID в лог — его стоит вписать.

После правки состава:
    .venv/bin/python src/people.py ingest ~/Downloads   # текст из PDF/DOCX
    .venv/bin/python src/people.py summarize            # недостающие версии для чата (Claude API)
    .venv/bin/python src/people.py check                # свип версий на личное
Версии для чата перед выкаткой читает человек: свип ловит слова, а не смысл.
"""
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from config import PEOPLE_DIR

GROUP_FILE = "_group.txt"
CHAT_SUFFIX = ".chat.txt"


class PersonError(Exception):
    """Ошибка поиска, понятная модели: в тексте — что делать дальше."""


@dataclass
class Person:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    mbti: str = ""
    about: str = ""
    files: list[str] = field(default_factory=list)
    tg_ids: list[int] = field(default_factory=list)
    tg_usernames: list[str] = field(default_factory=list)


def load_people(folder: Path = PEOPLE_DIR) -> list[Person]:
    path = folder / "people.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Кто есть в чате, но тест не проходил: ищется наравне с остальными, чтобы
    # бот честно сказал «данных нет», а не путал с тёзкой из базы.
    missing = [Person(id="", name=n) for n in raw.get("no_data", [])]
    return [Person(**p) for p in raw.get("people", [])] + missing


def roster(people: list[Person]) -> str:
    """Короткий список для системного промпта: кто есть и как его зовут."""
    lines = []
    for p in people:
        if not p.files:
            continue
        also = f" (ещё: {', '.join(p.aliases)})" if p.aliases else ""
        about = f", {p.about}" if p.about else ""
        lines.append(f"- {p.name}{also}: {p.mbti or 'тип не указан'}{about}")
    missing = [p.name for p in people if not p.files]
    if missing:
        lines.append(f"Тест не проходили, данных нет: {', '.join(missing)}")
    return "\n".join(lines)


def by_telegram(user_id: int, people: list[Person], username: str | None = None) -> Person | None:
    """Кто из базы пишет — по аккаунту Telegram, не по имени в чате.

    Сначала ID: его не сменить. Username — запасной путь для тех, чей ID
    ещё не известен: он уникален в Telegram, но его можно сменить и потом
    занять, поэтому у человека с известным ID username не проверяется.
    """
    found = next((p for p in people if user_id in p.tg_ids), None)
    if found or not username:
        return found
    name = username.casefold()
    return next((p for p in people
                 if not p.tg_ids and name in (u.casefold() for u in p.tg_usernames)), None)


# --- поиск человека --------------------------------------------------------------


def _norm(s: str) -> str:
    return s.strip().lstrip("@").casefold().replace("ё", "е")


def _stem(word: str) -> str:
    # Падеж меняет окончание: «Арины» → «арин», «Лёхе» → «лех».
    return word[:-1] if len(word) > 3 else word


def find_person(query: str, people: list[Person]) -> Person:
    """Человек по имени, кличке или имени в падеже.

    Неоднозначность и промах — ошибка со списком имён, а не тихий выбор
    первого попавшегося: модель сама уточнит или скажет, что профиля нет.
    """
    q = _norm(query)
    if not q:
        raise PersonError("пустое имя")

    def names(p: Person) -> list[str]:
        # Отдельные слова — только из имени человека с профилем («Ромашкин» из
        # «Марк Ромашкин»). Слова кличек и имён без данных не в счёт: иначе
        # «Соня» из клички «Соня Петрова» (так в паспорте зовут Киру) или
        # «Гоша» из «Гоша Пустой» (без данных) отнимали бы имя у того, кого
        # так и зовут.
        full = [_norm(n) for n in [p.name, *p.aliases]]
        words = [w for w in _norm(p.name).split() if len(w) >= 3] if p.files else []
        return full + words

    exact = [p for p in people if q in names(p)]
    if len(exact) == 1:
        return exact[0]
    fuzzy = exact or [
        p for p in people
        if any(" " not in n and (q.startswith(_stem(n)) or (len(q) >= 3 and n.startswith(q)))
               for n in names(p))
    ]
    if len(fuzzy) == 1:
        return fuzzy[0]
    if fuzzy:
        both = ", ".join(p.name for p in fuzzy)
        raise PersonError(f"под «{query}» подходят несколько: {both}. Уточни, о ком речь.")
    known = ", ".join(p.name for p in people if p.files)
    raise PersonError(f"заключения на «{query}» нет. Есть на: {known}")


def profile_text(person: Person, folder: Path = PEOPLE_DIR, detailed: bool = False) -> str:
    """Версия для чата; полное заключение — только при detailed.

    Нет версии для чата — ошибка, а не полное заключение взамен: при сбое
    бот должен сказать меньше, а не больше.
    """
    if not person.files:
        raise PersonError(f"по {person.name} нет данных: тест не проходил(а). "
                          "Пройдёт тест — появится в базе.")
    path = folder / (f"{person.id}.txt" if detailed else f"{person.id}{CHAT_SUFFIX}")
    if not path.exists():
        raise PersonError(f"профиль {person.name} ещё не подготовлен — скажи, что данных пока нет")
    return path.read_text(encoding="utf-8")


def group_text(folder: Path = PEOPLE_DIR) -> str:
    path = folder / GROUP_FILE.replace(".txt", CHAT_SUFFIX)
    if not path.exists():
        raise PersonError("общего разбора компании нет")
    return path.read_text(encoding="utf-8")


# --- извлечение текста ---------------------------------------------------------------


def _clean(text: str) -> str:
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(path: Path) -> str:
    """Текст PDF или DOCX. Картинки (графики профиля) не попадают: шкалы
    в заключениях продублированы таблицами и текстом."""
    if path.suffix.lower() == ".docx":
        xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
        paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
        return _clean("\n".join(re.sub(r"<[^>]+>", "", p) for p in paras))
    import pymupdf  # только для ingest: боту на сервере не нужен

    with pymupdf.open(path) as doc:
        return _clean("\n".join(page.get_text() for page in doc))


def ingest(source: Path, folder: Path = PEOPLE_DIR) -> None:
    raw = json.loads((folder / "people.json").read_text(encoding="utf-8"))
    jobs = [(p["id"], p["files"]) for p in raw.get("people", [])]
    jobs.append((GROUP_FILE.removesuffix(".txt"), raw.get("group", [])))
    for pid, files in jobs:
        if not files:
            continue
        parts = [f"=== {name} ===\n{extract(source / name)}" for name in files]
        out = folder / f"{pid}.txt"
        out.write_text("\n\n".join(parts), encoding="utf-8")
        print(f"{out.name}: {len(files)} файл(ов), {out.stat().st_size // 1024} КБ")


# --- версия для общего чата -----------------------------------------------------------

CHAT_VERSION_PROMPT = """\
Перед тобой психологическое заключение (MMPI/СМИЛ + MBTI) на {name}. По нему \
бот-психолог будет отвечать на вопросы друзей в общем групповом чате. Сделай \
из заключения версию для общего чата: то, что о человеке можно знать друзьям.

Оставь, своими словами и понятно неспециалисту:
- тип MBTI (и соционики, если есть), как он думает, решает, общается;
- реакции на стресс, конфликт, злость, обиду, критику — через характер;
- как поддержать в трудный момент, как с ним лучше ладить и договариваться;
- сильные стороны, мотивация, стиль работы и отдыха, роль в компании;
- пары и связки с людьми из компании, если они разобраны (без интимного);
- как человек менялся между замерами — на уровне характера;
- нейтральные дополнительные шкалы с баллом, если он заметный (лидерство, \
соперничество, альтруизм, социальная ответственность, интерес к эстетике и \
т. п.): «соперничество — 21, очень низкое». Это опоры для сравнений и рейтингов.

Убери полностью — не пересказывай, не смягчай, не намекай, что это было:
- здоровье, тело, соматику, ипохондрию, болезни, лекарства;
- депрессивные эпизоды, мысли о смерти, кризисы, срывы;
- зависимости, сексуальность, интимное;
- семью, родителей, детство, травмы, бывших, романтические истории;
- основные клинические шкалы (1–0, L, F, K) с номерами и баллами, \
клинические названия (психопатия, паранойя, шизоидность, истерия, \
психастения, гипомания), диагнозы и зоны «нормы/патологии»;
- баллы и личные подробности других людей (только связь «у него с X похоже»);
- даты рождения, места работы и учёбы, города, имена вне компании.

Если повышение клинической шкалы видно в обычном характере, опиши черту \
бытовыми словами без источника («вспыхивает быстро, отходит долго»), но \
только если это тактично сказать при самом человеке.

Пиши связным текстом по-русски, 400–900 слов, без вступлений и пометок о том, \
что было вырезано. Только версия для чата.

Заключение:
{text}"""

# Свип на личное: ловит слова, а не смысл, поэтому дополняет чтение человеком,
# а не заменяет его. Каждое попадание — посмотреть глазами.
SENSITIVE = re.compile(
    r"депресс|суицид|самоубий|смерт|здоровь|болез|болел|болит|ипохондр|соматич|"
    r"диагноз|психопат|шизо|паранои|параноид|истери|психастен|гипоман|алкогол|"
    r"наркот|(?<!не)зависимост|сексуал|интим|травм|насили|развод|бывш|родител|"
    r"\bмам(а|ы|е|у|ой|ин\w*)\b|\bпап(а|ы|е|у|ой|ин\w*)\b|\bмат(ь|ери|ерью)\b|"
    r"\bотц\w*|\bотец\b|лекарств|таблет|антидепр|"
    r"д\.\s?р\.|дата рождения|шкал[аеы]? ?\d",
    re.IGNORECASE,
)


def sensitive_hits(text: str) -> list[str]:
    return [text[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")
            for m in SENSITIVE.finditer(text)]


def summarize(folder: Path = PEOPLE_DIR, model: str = "claude-opus-5-5", redo: bool = False) -> None:
    """Готовит недостающие версии для чата. Готовые не трогает: их правил
    человек после проверки, и повторный прогон стёр бы эти правки."""
    import anthropic  # только для подготовки данных

    client = anthropic.Anthropic()
    people = [p for p in load_people(folder) if p.files]
    jobs = [(p.id, p.name) for p in people] + [(GROUP_FILE.removesuffix(".txt"), "всю компанию")]
    if not redo:
        jobs = [(pid, name) for pid, name in jobs if not (folder / f"{pid}{CHAT_SUFFIX}").exists()]
    if not jobs:
        print("все версии для чата на месте; пересоздать — summarize --redo")
        return

    def one(job: tuple[str, str]) -> str:
        pid, name = job
        text = (folder / f"{pid}.txt").read_text(encoding="utf-8")
        response = client.messages.create(
            model=model,
            max_tokens=8000,
            output_config={"effort": "high"},
            messages=[{"role": "user", "content": CHAT_VERSION_PROMPT.format(name=name, text=text)}],
        )
        if response.stop_reason not in ("end_turn", "stop_sequence"):
            return f"{pid}: ✗ {response.stop_reason}, версия не записана"
        out = "".join(b.text for b in response.content if b.type == "text").strip()
        (folder / f"{pid}{CHAT_SUFFIX}").write_text(out, encoding="utf-8")
        return f"{pid}: {len(out.split())} слов, вход {response.usage.input_tokens}, выход {response.usage.output_tokens}"

    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, jobs):
            print(line)


def check(folder: Path = PEOPLE_DIR) -> int:
    total = 0
    for path in sorted(folder.glob(f"*{CHAT_SUFFIX}")):
        hits = sensitive_hits(path.read_text(encoding="utf-8"))
        total += len(hits)
        print(f"{path.name}: {len(hits)}")
        for h in hits:
            print(f"   …{h}…")
    return total


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ingest" and len(sys.argv) == 3:
        ingest(Path(sys.argv[2]).expanduser())
    elif cmd == "summarize":
        summarize(redo="--redo" in sys.argv)
    elif cmd == "check":
        sys.exit(1 if check() else 0)
    else:
        raise SystemExit("usage: people.py ingest <папка> | summarize [--redo] | check")
