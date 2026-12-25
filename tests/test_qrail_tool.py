from tools.qrail_tool import search_flights, search_trains


def test_search_flights_handles_missing_qrail_key():
    result = search_flights("Delhi to Mumbai")
    assert isinstance(result, str)
    assert len(result) > 40
    lowered = result.lower()
    assert (
        "airline:" in lowered
        or "flight no:" in lowered
        or "no live flight" in lowered
        or "api key is missing" in lowered
    )


def test_search_trains_handles_missing_qrail_key():
    result = search_trains("Delhi to Jaipur")
    assert isinstance(result, str)
    assert len(result) > 40
    assert "Train" in result or "Jaipur" in result or "https://" in result or "No train" in result
