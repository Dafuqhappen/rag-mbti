"""Сторож публичного репозитория: личные данные друзей не попадают в git.

Профили лежат в private/ (в .gitignore), но имя могло проскочить в пример
промпта, комментарий или тест — так уже было. Тест берёт из закрытого
people.json то, что узнаёт человека: username и ID Telegram, полные имена
и клички из нескольких слов, фамилии, имена исходных файлов, — и ищет их во
всех файлах, которые git может забрать (отслеживаемые и новые, кроме
игнорируемых). Одиночные имена («Макс», «Аня») не проверяем: они обычны и
сами по себе человека не выдают.

Без private/people/people.json (CI, чужой клон) тест пропускается.
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "private" / "people" / "people.json"


def identifying_tokens(raw: dict) -> set[str]:
    tokens: set[str] = set()
    names = [n for p in raw.get("people", []) for n in [p["name"], *p.get("aliases", [])]]
    names += raw.get("no_data", [])
    for n in names:
        words = n.split()
        if len(words) > 1:
            tokens.add(n)
            last = words[-1]
            if len(last) >= 5 and last[0].isupper():  # фамилия, а не «деньги»
                tokens.add(last)
    for p in raw.get("people", []):
        tokens.update(p.get("tg_usernames", []))
        tokens.update(str(i) for i in p.get("tg_ids", []))
        tokens.update(Path(f).stem for f in p.get("files", []))
    tokens.update(Path(f).stem for f in raw.get("group", []))
    return tokens


def committable_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in out.split("\n") if f and "node_modules/" not in f]


@pytest.mark.skipif(not MANIFEST.exists(), reason="нет закрытого people.json")
def test_no_friend_identifiers_in_git():
    tokens = identifying_tokens(json.loads(MANIFEST.read_text(encoding="utf-8")))
    pattern = re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in sorted(tokens)),
                         re.IGNORECASE)
    hits = []
    for path in committable_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        for m in pattern.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            hits.append(f"{path.relative_to(ROOT)}:{line}: {m.group(0)}")
    assert not hits, "личные данные в файлах для git:\n" + "\n".join(hits)


def test_tokens_cover_what_identifies_and_skip_common_words():
    raw = {"people": [{"name": "Кира", "aliases": ["Соня Петрова", "котик деньги"],
                       "tg_usernames": ["kira_tg"], "tg_ids": [42], "files": ["Kira_mmpi_01.pdf"]}],
           "no_data": ["Федя Пустой"], "group": ["group.pdf"]}
    tokens = identifying_tokens(raw)
    assert {"Соня Петрова", "Петрова", "kira_tg", "42", "Kira_mmpi_01", "Пустой"} <= tokens
    assert "Кира" not in tokens and "деньги" not in tokens
