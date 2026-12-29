"""`cambio table`: the browser game's session, played to the end at every table size."""

import json
import random
import threading
import urllib.request

import pytest

from cambio.game import load_rules
from cambio.table import AREAS, Session, make_handler

RULES = load_rules()


def _play_out(s: Session, rng: random.Random, probs_seen: list) -> dict:
    for _ in range(5000):
        st = s.state()
        if st["over"]:
            return st
        if st["my_move"]:
            for seat in st["seats"]:
                for slot in seat["slots"]:
                    if "probs" in slot:
                        probs_seen.append(slot["probs"])
                        assert "card" not in slot          # only cards you do not know
            opts = [o["action"] for o in st["buttons"]]
            opts += [sl["option"]["action"] for se in st["seats"] for sl in se["slots"]
                     if "option" in sl]
            if st["deck"]["option"]:
                opts.append(st["deck"]["option"]["action"])
            s.act(rng.choice(opts))
        else:
            s.advance()
    raise AssertionError("game did not end")


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8])
def test_a_game_plays_to_the_end_at_every_size(n, tmp_path):
    s = Session(RULES, players=n, probs=True, predictor=None, winprob=None, out=tmp_path, seed=n)
    seen: list = []
    st = _play_out(s, random.Random(n), seen)
    assert [se["area"] for se in st["seats"] if se["me"]] == [AREAS[n][0]]
    assert sorted(se["area"] for se in st["seats"]) == sorted(AREAS[n])
    assert st["result"] and all("score" in se for se in st["seats"])
    # the deck's next card and every hidden card get a distribution that sums to 1
    assert seen and all(abs(sum(p["p"]) - 1) < 1e-3 for p in seen)
    rec = json.loads((tmp_path / "games.jsonl").read_text().splitlines()[-1])
    assert rec["players"] == n and rec["source"] == "table"


def test_the_server_answers_and_refuses_illegal_moves(tmp_path):
    s = Session(RULES, players=3, predictor=None, winprob=None, out=tmp_path, seed=1)
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"Cambio" in urllib.request.urlopen(base + "/").read()
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert st["players"] == 3
        req = urllib.request.Request(base + "/api/act", data=b'{"action": 9999}',
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
        req = urllib.request.Request(base + "/api/new", data=b'{"players": 6}')
        assert json.loads(urllib.request.urlopen(req).read())["players"] == 6
    finally:
        srv.shutdown()
