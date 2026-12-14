from castle.web import make_app


class Stub:
    def move(self, moves: list[str], playouts: int) -> dict[str, int]:
        if not moves:
            raise ValueError("bad")
        return {"n": len(moves)}


def test_play_page_and_api() -> None:
    c = make_app(Stub()).test_client()
    assert b"CASTLE" in c.get("/").data
    assert c.get("/static/play.js").status_code == 200
    assert c.post("/api/move", json={"moves": ["e2e4"]}).json == {"n": 1}
    assert c.post("/api/move", json={}).status_code == 400
