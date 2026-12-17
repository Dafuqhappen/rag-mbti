"""Claude в чате друзей: без сети и без ключа, профили — во временной папке.

Проверяем то, что решает наш код: кого находит поиск по имени, что видят
инструменты, кому бот отвечает, как цикл передаёт результаты инструментов,
как считаются деньги и лимиты. Имена условные: репозиторий публичный.
"""
import asyncio
import json
from datetime import date
from types import SimpleNamespace as NS

import pytest

import claude_chat as cc
import people


@pytest.fixture
def folder(tmp_path):
    roster = {
        "people": [
            {"id": "a", "name": "Соня", "aliases": ["Софья"], "mbti": "ENFP-T", "files": ["a.pdf"],
             "tg_ids": [111]},
            {"id": "b", "name": "Марк Ромашкин", "aliases": ["Марк"], "mbti": "ENTP", "files": ["b.pdf"]},
            {"id": "c", "name": "Марк Лютиков", "aliases": ["Марк"], "mbti": "ENTP", "files": ["c.pdf"]},
            {"id": "d", "name": "Гоша", "aliases": ["Георгий"], "mbti": "INTJ", "files": ["d.pdf"]},
        ],
        "group": ["g.pdf"],
        "no_data": ["Гоша Пустой"],
    }
    (tmp_path / "people.json").write_text(json.dumps(roster, ensure_ascii=False), encoding="utf-8")
    for pid in "abcd":
        (tmp_path / f"{pid}.txt").write_text(f"полное {pid}: шкала 2 = 7{pid}", encoding="utf-8")
        (tmp_path / f"{pid}.chat.txt").write_text(f"для чата {pid}", encoding="utf-8")
    (tmp_path / "_group.txt").write_text("роли полностью", encoding="utf-8")
    (tmp_path / "_group.chat.txt").write_text("роли в компании", encoding="utf-8")
    return tmp_path


# --- поиск человека -------------------------------------------------------------------


@pytest.mark.parametrize("query, pid", [
    ("Соня", "a"), ("соня", "a"), ("Сони", "a"), ("Софья", "a"),
    ("Георгия", "d"), ("Ромашкин", "b"), ("Марк Лютиков", "c"),
])
def test_find_person(folder, query, pid):
    assert people.find_person(query, people.load_people(folder)).id == pid


def test_ambiguous_name_lists_both(folder):
    with pytest.raises(people.PersonError, match="несколько: Марк Ромашкин, Марк Лютиков"):
        people.find_person("Марка", people.load_people(folder))


def test_unknown_name_lists_known(folder):
    with pytest.raises(people.PersonError, match="нет. Есть на: Соня") as err:
        people.find_person("Тоня", people.load_people(folder))
    assert "Пустой" not in str(err.value)  # без данных — не «есть на»


def test_roster_names_types_and_aliases(folder):
    text = people.roster(people.load_people(folder))
    assert "- Соня (ещё: Софья): ENFP-T" in text
    assert text.splitlines()[-1] == "Тест не проходили, данных нет: Гоша Пустой"
    assert len(text.splitlines()) == 5


def test_no_data_member_says_take_the_test(folder):
    with pytest.raises(cc.ToolError, match="нет данных.*Пройдёт тест"):
        cc.run_tool("profile", {"name": "Гоша Пустой"}, None, folder)


def test_first_name_belongs_to_person_with_data(folder):
    # «Гоша» — Гоша с профилем; «Гоша Пустой» без данных находится только целиком.
    found = people.find_person("Гоша", people.load_people(folder))
    assert found.name == "Гоша" and found.files
    assert not people.find_person("Гоша Пустой", people.load_people(folder)).files


def test_alias_words_do_not_steal_names():
    # Киру по паспорту зовут Соня, но «Соня» в компании — другой человек.
    crowd = [people.Person("k", "Кира", ["Соня Петрова"], files=["k"]),
             people.Person("s", "Соня", ["Сонечка"], files=["s"])]
    assert people.find_person("Соня", crowd).id == "s"
    assert people.find_person("Сони", crowd).id == "s"
    assert people.find_person("Соня Петрова", crowd).id == "k"


def test_tools_give_chat_versions(folder):
    assert cc.run_tool("profile", {"name": "Сони"}, None, folder) == "для чата a"
    assert cc.run_tool("group", {}, None, folder) == "роли в компании"
    with pytest.raises(cc.ToolError, match="нет инструмента"):
        cc.run_tool("delete_all", {}, None, folder)
    with pytest.raises(cc.ToolError, match="Есть на"):
        cc.run_tool("profile", {"name": "Федя"}, None, folder)


# --- полное заключение: только самому человеку --------------------------------------------


def test_detailed_only_about_yourself(folder):
    crowd = people.load_people(folder)
    sonya = people.by_telegram(111, crowd)
    assert sonya.name == "Соня"
    assert cc.run_tool("profile", {"name": "Соня", "detailed": True}, sonya, folder) == "полное a: шкала 2 = 7a"
    # Соня просит чужое полное — код не отдаёт, как бы модель ни уговаривали.
    with pytest.raises(cc.ToolError, match="только самому человеку"):
        cc.run_tool("profile", {"name": "Гоша", "detailed": True}, sonya, folder)
    # Автор не узнан по Telegram (имя в чате можно сменить) — полного нет ни о ком.
    with pytest.raises(cc.ToolError, match="только самому человеку"):
        cc.run_tool("profile", {"name": "Соня", "detailed": True}, None, folder)
    assert people.by_telegram(999, crowd) is None


def test_username_is_fallback_only_without_id():
    crowd = [people.Person("l", "Лёва", files=["l"], tg_usernames=["Lev_Tg"]),
             people.Person("s", "Соня", files=["s"], tg_ids=[111], tg_usernames=["sonya"])]
    assert people.by_telegram(555, crowd, "lev_tg").name == "Лёва"  # регистр не важен
    # У Сони есть ID: чужой аккаунт с её (сменённым и занятым) username — не она.
    assert people.by_telegram(777, crowd, "sonya") is None
    assert people.by_telegram(111, crowd, "anything").name == "Соня"
    assert people.by_telegram(555, crowd, None) is None


def test_no_chat_version_fails_closed(folder):
    # Сбой подготовки данных — бот говорит меньше, а не отдаёт полное.
    (folder / "b.chat.txt").unlink()
    with pytest.raises(cc.ToolError, match="не подготовлен"):
        cc.run_tool("profile", {"name": "Ромашкин"}, None, folder)


def test_user_message_says_who_asks_by_account():
    sonya = people.Person("a", "Соня", files=["a"], tg_ids=[111])
    known = cc.build_user_message("что про меня?", "Сонечка ✨", "", None, sonya)
    assert "по аккаунту Telegram: это Соня из базы" in known
    unknown = cc.build_user_message("что про меня?", "Соня", "", None, None)
    assert "не привязан" in unknown


@pytest.mark.parametrize("text", [
    "в 2022 был депрессивный эпизод", "ипохондрический фон", "шкала 8 = 82",
    "отношения с мамой", "развёлся с бывшей", "психопатия выше нормы", "д.р. 05.12.1995",
    "следит за здоровьем", "зависимость от сладкого",
])
def test_sweep_catches_personal(text):
    assert people.sensitive_hits(text)


@pytest.mark.parametrize("text", [
    "соперничество — 21, очень низкое", "вспыхивает быстро, отходит долго",
    "как поддержать после ссоры", "лидерство выше среднего", "материал для трека",
    "независимость от авторитетов — 63", "здоровый скептицизм",
])
def test_sweep_quiet_on_character(text):
    assert people.sensitive_hits(text) == []


def test_missing_manifest_means_nobody(tmp_path):
    assert people.load_people(tmp_path) == []
    assert "ни на кого" in cc.system_prompt(people.roster([]))


# --- кому отвечаем ------------------------------------------------------------------------


def test_addressing():
    assert cc.is_addressed("эй @MbtiBot почему так?", None, "mbtibot", 99)
    assert cc.is_addressed("а почему?", 99, "mbtibot", 99)
    assert not cc.is_addressed("а почему?", 1, "mbtibot", 99)
    assert not cc.is_addressed("бот красавчик", None, "mbtibot", 99)
    assert cc.strip_mention("@mbtibot почему так?", "mbtibot") == "почему так?"


def test_buffer_keeps_last_n():
    buf = cc.ChatBuffer(2)
    for i in range(3):
        buf.add("Гоша", f"m{i}")
    assert buf.render() == "Гоша: m1\nГоша: m2"


# --- цикл запросов ----------------------------------------------------------------------


def text_block(t):
    return NS(type="text", text=t)


def tool_block(name, args, id_="t1"):
    return NS(type="tool_use", name=name, input=args, id=id_)


def resp(stop, content, i=100, o=10):
    return NS(stop_reason=stop, content=content, usage=NS(input_tokens=i, output_tokens=o))


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    async def _create(self, **kw):
        # Копия списка: цикл дописывает messages после вызова.
        self.calls.append({**kw, "messages": list(kw["messages"])})
        return self._responses.pop(0)


def test_loop_passes_profiles_and_errors(folder, monkeypatch):
    real = cc.run_tool
    monkeypatch.setattr(cc, "run_tool", lambda n, a, me: real(n, a, me, folder))

    fake = FakeClient([
        resp("tool_use", [tool_block("profile", {"name": "Сони"}),
                          tool_block("profile", {"name": "Тоня"}, "t2")]),
        resp("end_turn", [text_block("Соня тревожится по-доброму")], i=300, o=40),
    ])
    r = asyncio.run(cc.answer(fake, "SYS", "почему Соня такая?"))
    assert r.text == "Соня тревожится по-доброму"
    assert (r.input_tokens, r.output_tokens) == (400, 50)
    assert r.cost_usd == pytest.approx((400 * 2 + 50 * 10) / 1e6)
    results = fake.calls[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["t1", "t2"]
    assert results[0]["content"] == "для чата a"
    assert results[1]["is_error"] is True and "Есть на" in results[1]["content"]
    assert fake.calls[0]["system"] == "SYS"
    assert fake.calls[0]["fallbacks"] == "default"
    assert fake.calls[0]["output_config"] == {"effort": cc.AI_EFFORT}


def test_refusal():
    r = asyncio.run(cc.answer(FakeClient([resp("refusal", [])]), "S", "?"))
    assert r.text == "Тут я пас 🙅"


def test_rounds_are_capped(monkeypatch):
    monkeypatch.setattr(cc, "run_tool", lambda n, a, me: "роли")
    loop = FakeClient([resp("tool_use", [tool_block("group", {})]) for _ in range(cc.MAX_ROUNDS)])
    r = asyncio.run(cc.answer(loop, "S", "?"))
    assert len(loop.calls) == cc.MAX_ROUNDS
    assert r.text.startswith("Запутался")


# --- лимиты ---------------------------------------------------------------------------------


def test_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "AI_USER_DAILY", 2)
    monkeypatch.setattr(cc, "AI_DAILY_USD", 1.0)
    usage = cc.Usage(tmp_path / "u.sqlite")
    d = date(2026, 12, 16)
    cheap = cc.Reply("", 100, 10)
    assert cc.limit_message(usage, d, 1) is None
    usage.record(d, 1, cheap)
    usage.record(d, 1, cheap)
    assert "вопросов" in cc.limit_message(usage, d, 1)
    assert cc.limit_message(usage, d, 2) is None
    usage.record(d, 2, cc.Reply("", 500_000, 0))  # $1 по цене входа $2
    assert "бюджет" in cc.limit_message(usage, d, 3)
    assert cc.limit_message(usage, date(2026, 12, 17), 3) is None


# --- форма ответа -----------------------------------------------------------------------------


def test_bold_becomes_telegram_html():
    assert cc.to_telegram_html("**Соня** и **Гоша**: дружат") == "<b>Соня</b> и <b>Гоша</b>: дружат"


def test_html_specials_are_escaped_and_odd_stars_dropped():
    assert cc.to_telegram_html("a < b & **c > d**") == "a &lt; b &amp; <b>c &gt; d</b>"
    assert cc.to_telegram_html("обрезано на **середи") == "обрезано на середи"
    assert cc.to_plain("**Соня** рулит") == "Соня рулит"


def test_system_prompt_states_limits():
    text = cc.system_prompt("- Соня")
    assert f"до {cc.AI_USER_DAILY} вопросов в день" in text
    assert f"${cc.AI_DAILY_USD:g} в день на весь чат" in text


def test_quota_counts_this_question(monkeypatch):
    monkeypatch.setattr(cc, "AI_USER_DAILY", 15)
    monkeypatch.setattr(cc, "AI_DAILY_USD", 3.0)
    line = cc.quota_line("Соня", asked_today=4, spent_today=0.5)
    assert "у Соня после этого вопроса останется 10 из 15" in line
    assert "осталось около $2.50" in line
    assert "останется 0 из 15" in cc.quota_line("Соня", 20, 9.0)
    assert line in cc.build_user_message("сколько осталось?", "Соня", "", None, None, line)


# --- какие апдейты будят бота ---------------------------------------------------------------


def _update(chat_id: int, edited: bool):
    from datetime import datetime, timezone
    from telegram import Chat, Message, Update
    msg = Message(message_id=1, date=datetime.now(timezone.utc),
                  chat=Chat(id=chat_id, type="supergroup"), text="@bot ответь")
    return Update(update_id=1, **{"edited_message" if edited else "message": msg})


def test_edited_message_does_not_wake_the_bot():
    import bot
    f = bot.chat_message_filter(-100)
    assert f.check_update(_update(-100, edited=False))
    assert not f.check_update(_update(-100, edited=True))
    assert not f.check_update(_update(-200, edited=False))  # чужой чат


def test_private_chat_without_rag_points_to_group(monkeypatch):
    import asyncio
    import bot
    sent = []

    class Msg:
        async def reply_text(self, text):
            sent.append(text)

    update = type("U", (), {"message": Msg()})()
    monkeypatch.setattr(bot, "RAG_AVAILABLE", False)
    asyncio.run(bot.start(update, None))
    asyncio.run(bot.group_only(update, None))
    assert sent == [bot.GROUP_ONLY, bot.GROUP_ONLY]
    assert "общем чате" in bot.GROUP_ONLY
