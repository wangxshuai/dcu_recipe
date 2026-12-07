"""Real-service integration check; run with Recipe's venv and server-py on PYTHONPATH."""
import argparse
import base64
import json
from pathlib import Path
import time

import httpx
import deepinfer_app as bridge
from main import prepare_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--engine-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-context", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with httpx.Client(base_url=args.url, timeout=21600, trust_env=False) as client:
        health = client.get("/health"); health.raise_for_status()
        assert health.json()["frontend"] == "dcu_recipe" and not health.json()["mock"]
        (args.output / "health.json").write_text(json.dumps(health.json(), ensure_ascii=False, indent=2))
        assert client.get("/v1/models").status_code == 200

        def check(name, path, body, expected=(), status=200):
            started = time.perf_counter()
            response = client.post(path, json=body)
            elapsed = time.perf_counter() - started
            suffix = ".sse" if body.get("stream") else ".json"
            (args.output / (name + suffix)).write_text(response.text)
            assert response.status_code == status, (name, response.status_code, response.text[:1500])
            text = response.text if body.get("stream") else json.dumps(response.json(), ensure_ascii=False)
            for word in expected:
                assert word in text, (name, word, text[:1500])
            results.append(dict(name=name, status=status, elapsed_seconds=elapsed, response_bytes=len(response.content)))
            (args.output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(name, "PASS", round(elapsed, 3), flush=True)
            return response

        def chat(content, **kwargs):
            return dict(model="deepseek-v41", messages=[dict(role="user", content=content)],
                        temperature=0, max_tokens=128, **kwargs)

        for stream in (False, True):
            for protocol in ("chat/completions", "responses", "messages"):
                if protocol == "responses":
                    body = dict(model="deepseek-v41", input="中国的首都是哪里？只回答城市名。",
                                temperature=0, max_output_tokens=128, stream=stream)
                else:
                    body = chat("中国的首都是哪里？只回答城市名。", stream=stream)
                check(protocol.replace("/", "-") + ("-sse" if stream else "-json"), "/v1/" + protocol, body,
                      expected=("北京", "data:") if stream else ("北京",))
        multi = chat("placeholder")
        multi["messages"] = [dict(role="user", content="请记住验证码927413。"),
                             dict(role="assistant", content="我记住了。"),
                             dict(role="user", content="刚才的验证码是什么？只输出验证码。")]
        check("multi-turn", "/v1/chat/completions", multi, ("927413",))

        tools = [dict(type="function", function=dict(name="weather", description="查询城市温度",
            parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]
        body = chat("查询北京天气，请调用weather工具。")
        body.update(tools=tools, tool_choice=dict(type="function", function=dict(name="weather")))
        result = check("tool-call", "/v1/chat/completions", body).json()
        message = result["choices"][0]["message"]
        calls = message.get("tool_calls")
        assert calls and calls[0]["function"]["name"] == "weather", message
        assert isinstance(json.loads(calls[0]["function"]["arguments"]), dict)
        follow = chat("placeholder")
        follow["messages"] = body["messages"] + [message] + [dict(role="tool", tool_call_id=call["id"],
            content='{"city":"北京","temperature":23,"unit":"摄氏度"}') for call in calls]
        follow["tools"] = tools
        check("tool-result", "/v1/chat/completions", follow, ("23",))

        for filename, expected in (("carrots.jpeg", ("胡萝卜",)), ("ribs.jpeg", ("排骨",))):
            data = base64.b64encode((args.engine_repo / "examples/images" / filename).read_bytes()).decode()
            content = [dict(type="text", text="图片中的食材是什么？请用中文简短回答。"),
                       dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + data))]
            check("image-" + filename.split(".")[0], "/v1/chat/completions", chat(content), expected)

        bad = chat("hello"); bad["model"] = "DeepSeek-V4-Pro"
        check("bad-model", "/v1/chat/completions", bad, status=400)
        bad = chat("hello"); bad["max_tokens"] = 4097
        check("bad-output-budget", "/v1/chat/completions", bad, status=400)
        bad = chat("a " * (health.json()["backend"]["max_model_len"] + 32))
        check("bad-context-budget", "/v1/chat/completions", bad, status=400)
        check("removed-legacy-route", "/generate", dict(prompt="hello"), status=404)

        if args.long_context:
            filler = "Ordinary records mention clear skies, routine maintenance, and an uneventful day. "
            def long_body(repeats):
                return chat("Extract the three secret codes from the records.\nSTART_KEY=897321\n" +
                    filler * repeats + "\nMIDDLE_KEY=562407\n" + filler * repeats +
                    "\nEND_KEY=731926\nReturn START_KEY, MIDDLE_KEY, END_KEY in that order, just the three codes.")
            def count(body):
                prepared = prepare_request("chat_completions", json.dumps(body).encode(), options=bridge.OPTIONS)
                return len(bridge.ENCODING.encode(prepared.conversation_request.conversation))
            for target in (8000, 260000):
                low, high = 0, target
                while low + 1 < high:
                    middle = (low + high) // 2
                    if count(long_body(middle)) <= target: low = middle
                    else: high = middle
                body = long_body(low)
                actual = count(body)
                result = check(f"retrieval-{target}", "/v1/chat/completions", body,
                               ("897321", "562407", "731926")).json()
                assert result["usage"]["prompt_tokens"] == actual, (actual, result["usage"])
                results[-1].update(target_prompt_tokens=target, actual_prompt_tokens=actual)
        check("text-after-errors-and-long", "/v1/chat/completions", chat("3加4等于多少？只回答数字。"), ("7",))
        assert client.get("/health").status_code == 200
        (args.output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("RECIPE_ONLINE_ALL_PASS", len(results), flush=True)


if __name__ == "__main__":
    main()
